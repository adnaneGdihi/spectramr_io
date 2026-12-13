//! Sliding-window inference around a torch predictor: the window plan, the batched patch gather
//! and the Gaussian overlap-add that the owner (`infrastructure/inference/sliding_window.py`,
//! `sliding_window_inference` and `sliding_window_inference_2d`) runs around its model call. The
//! model forward stays in torch; this owns the two halves around it, on the host here and on a
//! CUDA tensor in `backend::cuda::window`, both from this one plan.
//!
//! A 2-D call is a 3-D call with a unit depth: the owner's stride, padding and Gaussian give the
//! same values on a depth of 1 (stride 1, no pad, a factor `exp(-0) = 1`).
//!
//! Placement is the owner's: stride `max(1, int(p * (1 - overlap)))`; the volume padded at the
//! end of each axis until the last window ends on the padded edge (`p - n` when `n <= p`); the
//! pad mirrors (`F.pad` "reflect") when every pad is shorter than its axis, else replicates; the
//! windows start at `0, s, 2s, ..` along each axis and are visited depth-major, then rows, then
//! columns. Every voxel sums its windows in that visiting order, so the overlap-add is the owner's
//! sequential `+=` order, on any thread count and on the device.

pub mod extract;
pub mod stitch;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_half;
#[cfg(test)]
mod tests_stitch;

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::math::pad::{PadMode, pad_map};

/// The owner's Gaussian sigma as a fraction of the window side (`create_gaussian_weight_3d`).
pub const SIGMA_SCALE: f64 = 0.125;
/// The owner's floor on the summed weight before it divides (`count_buffer.clamp(min=1e-8)`).
pub const COUNT_FLOOR: f32 = 1e-8;

/// The `(accumulator, prediction)` dtypes the overlap-add runs, named as both backends name
/// their bodies. The 3-D owner accumulates in the prediction's dtype (a float16 buffer takes each
/// float32 `p * w` through a float32 add rounded to float16); the 2-D owner always in float32, so
/// float64 and float16 predictions there are the mixed pairs. bfloat16 is refused: the target
/// P100/V100 GPUs have no bfloat16 arithmetic.
pub const PAIRS: [(DType, DType, &str); 7] = [
    (DType::F32, DType::F32, "f32_f32"),
    (DType::F64, DType::F64, "f64_f64"),
    (DType::F32, DType::F64, "f32_f64"),
    (DType::C64, DType::C64, "c64_c64"),
    (DType::C128, DType::C128, "c128_c128"),
    (DType::F16, DType::F16, "f16_f16"),
    (DType::F32, DType::F16, "f32_f16"),
];

/// The name of the `(acc, pred)` pair, or a `TypeError` naming what is supported.
pub fn pair(acc: DType, pred: DType) -> Result<&'static str> {
    PAIRS
        .iter()
        .find(|p| p.0 == acc && p.1 == pred)
        .map(|p| p.2)
        .ok_or_else(|| {
            Error::Type(format!(
                "the overlap-add accumulates {} predictions into {}: supported (acc, pred) pairs \
                 are {:?}",
                pred.name(),
                acc.name(),
                PAIRS.map(|p| (p.0.name(), p.1.name()))
            ))
        })
}

/// The accumulator name of `acc` for the in-place normalisation. A float16 accumulator raises:
/// the owner divides it by the float32 count into float32, so it is widened (exactly) first.
pub fn norm_name(acc: DType) -> Result<&'static str> {
    if acc == DType::F16 {
        return Err(Error::Type(
            "a float16 accumulator is divided into float32 (the owner's promotion): widen it to \
             float32 first, which is exact"
                .into(),
        ));
    }
    pair(acc, acc).map(|n| &n[..n.find('_').unwrap_or(n.len())])
}

/// How the end of each axis is extended before the windows are cut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Edge {
    /// Every axis is already covered.
    None,
    /// `F.pad(..., mode="reflect")`: every pad is shorter than its axis.
    Reflect,
    /// `F.pad(..., mode="replicate")`: some pad is not.
    Replicate,
}

impl Edge {
    pub fn name(self) -> &'static str {
        match self {
            Edge::None => "none",
            Edge::Reflect => "reflect",
            Edge::Replicate => "replicate",
        }
    }

    /// The code the device kernels read (`window.cu`).
    pub fn code(self) -> u32 {
        match self {
            Edge::None | Edge::Replicate => 0,
            Edge::Reflect => 1,
        }
    }
}

/// The weighting a window's prediction is blended with.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Blend {
    Gaussian,
    Constant,
}

impl Blend {
    /// The owner treats every mode but `"gaussian"` as constant; this refuses the names it does
    /// not know instead (the config schema advertises exactly these two).
    pub fn parse(mode: &str) -> Result<Blend> {
        match mode {
            "gaussian" => Ok(Blend::Gaussian),
            "constant" => Ok(Blend::Constant),
            _ => Err(Error::Value(format!(
                "sliding-window mode {mode:?} is not one of ['gaussian', 'constant']"
            ))),
        }
    }
}

/// Where the windows of one call go: spatial dims depth-first, a 2-D call with depth 1.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub size: [usize; 3],
    pub roi: [usize; 3],
    pub stride: [usize; 3],
    pub padded: [usize; 3],
    pub edge: Edge,
    /// Windows along each axis.
    pub counts: [usize; 3],
}

fn three(v: &[usize], what: &str) -> Result<[usize; 3]> {
    match *v {
        [h, w] => Ok([1, h, w]),
        [d, h, w] => Ok([d, h, w]),
        _ => Err(Error::Value(format!(
            "{what} must have 2 or 3 spatial dims, got {v:?}"
        ))),
    }
}

impl Plan {
    /// The owner's placement of `roi` windows over a `size` volume at `overlap`. An empty axis,
    /// a zero window side or an overlap outside `[0, 1)` (the schema's bounds) raises.
    pub fn new(size: &[usize], roi: &[usize], overlap: f64) -> Result<Plan> {
        if size.len() != roi.len() {
            return Err(Error::Value(format!(
                "roi_size {roi:?} does not match the {} spatial dims of {size:?}",
                size.len()
            )));
        }
        let (size, roi) = (three(size, "the input")?, three(roi, "roi_size")?);
        if size.contains(&0) || roi.contains(&0) {
            return Err(Error::Value(format!(
                "sliding windows need non-empty axes and windows, got size {size:?} roi {roi:?}"
            )));
        }
        if !(0.0..1.0).contains(&overlap) {
            return Err(Error::Value(format!(
                "overlap must be in [0, 1), got {overlap}"
            )));
        }
        // Python's int(p * (1 - overlap)): the f64 product truncated, non-negative here.
        let stride = roi.map(|p| ((p as f64 * (1.0 - overlap)) as usize).max(1));
        let pad = [0, 1, 2].map(|a| {
            if size[a] > roi[a] {
                (stride[a] - (size[a] - roi[a]) % stride[a]) % stride[a]
            } else {
                roi[a] - size[a]
            }
        });
        let edge = if pad == [0; 3] {
            Edge::None
        } else if (0..3).all(|a| pad[a] < size[a]) {
            Edge::Reflect
        } else {
            Edge::Replicate
        };
        let padded = [0, 1, 2].map(|a| size[a] + pad[a]);
        let counts = [0, 1, 2].map(|a| (padded[a] - roi[a]) / stride[a] + 1);
        Ok(Plan {
            size,
            roi,
            stride,
            padded,
            edge,
            counts,
        })
    }

    /// Windows in the whole call.
    pub fn windows(&self) -> usize {
        self.counts.iter().product()
    }

    /// Voxels of one window.
    pub fn window_voxels(&self) -> usize {
        self.roi.iter().product()
    }

    /// Voxels of the unpadded volume.
    pub fn voxels(&self) -> usize {
        self.size.iter().product()
    }

    /// The per-axis window indices of window `l` (depth-major visiting order).
    pub fn index(&self, l: usize) -> [usize; 3] {
        let [_, k1, k2] = self.counts;
        [l / (k1 * k2), (l / k2) % k1, l % k2]
    }

    /// The padded-volume origin of window `l`.
    pub fn origin(&self, l: usize) -> [usize; 3] {
        let k = self.index(l);
        [0, 1, 2].map(|a| k[a] * self.stride[a])
    }

    /// The source index of every padded position along axis `a` (the owner's `F.pad`).
    pub fn axis_map(&self, a: usize) -> Result<Vec<isize>> {
        let mode = match self.edge {
            Edge::Reflect => PadMode::Reflect,
            Edge::None | Edge::Replicate => PadMode::Edge,
        };
        pad_map(self.size[a], 0, self.padded[a] - self.size[a], mode, a)
    }

    /// The windows along axis `a` that cover position `z`: `k * s <= z < k * s + p`.
    pub fn cover(&self, a: usize, z: usize) -> std::ops::Range<usize> {
        let (p, s) = (self.roi[a], self.stride[a]);
        let lo = if z + 1 > p {
            (z + 1 - p).div_ceil(s)
        } else {
            0
        };
        let hi = (z / s + 1).min(self.counts[a]);
        lo..hi.max(lo)
    }

    /// `first .. first + count` lies inside the call's windows.
    pub fn check_range(&self, first: usize, count: usize) -> Result<()> {
        match first.checked_add(count) {
            Some(end) if end <= self.windows() => Ok(()),
            _ => Err(Error::Index(format!(
                "windows {first}..{first}+{count} outside the call's {}",
                self.windows()
            ))),
        }
    }

    /// The bounding box `[lo, hi)` of windows `first .. first + count` inside the unpadded volume.
    pub fn bbox(&self, first: usize, count: usize) -> ([usize; 3], [usize; 3]) {
        let mut lo = self.size;
        let mut hi = [0; 3];
        for l in first..first + count {
            let o = self.origin(l);
            for (a, &oa) in o.iter().enumerate() {
                if oa < self.size[a] {
                    lo[a] = lo[a].min(oa);
                    hi[a] = hi[a].max((oa + self.roi[a]).min(self.size[a]));
                }
            }
        }
        (lo, [0, 1, 2].map(|a| hi[a].max(lo[a])))
    }

    /// The Gaussian's divisor `2 sigma^2` for a side of `p`, rounded to float32 as torch rounds
    /// the Python scalar it divides by.
    pub fn gaussian_divisor(p: usize) -> f32 {
        let sigma = p as f64 * SIGMA_SCALE;
        (2.0 * sigma * sigma) as f32
    }

    /// One axis of the owner's Gaussian (`gaussian_1d`) in float32: `c = i - (p - 1) / 2`,
    /// `exp(-(c * c) / divisor)`. The device multiplies by `1 / divisor` instead, as torch's CUDA
    /// division by a scalar does (`window.cu`), and rounds `exp` correctly (`exp_f32`).
    pub fn gaussian_axis(p: usize) -> Vec<f32> {
        let div = Self::gaussian_divisor(p);
        let half = ((p as f64 - 1.0) / 2.0) as f32;
        (0..p)
            .map(|i| {
                let c = i as f32 - half;
                (-(c * c) / div).exp()
            })
            .collect()
    }

    /// The window weight `(pd, ph, pw)` row-major: the outer product `(gd * gh) * gw` of the
    /// axes, or ones.
    pub fn weight(&self, blend: Blend) -> Vec<f32> {
        let n = self.window_voxels();
        if blend == Blend::Constant {
            return vec![1.0; n];
        }
        let [gd, gh, gw] = self.roi.map(Self::gaussian_axis);
        let mut w = Vec::with_capacity(n);
        for &d in &gd {
            for &h in &gh {
                let dh = d * h;
                w.extend(gw.iter().map(|&x| dh * x));
            }
        }
        w
    }
}
