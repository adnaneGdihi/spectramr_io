//! `SliceProfileTransform` (`data/transforms/slice_profile.py:100`): each present key's image is
//! correlated along `z_axis` with the slice profile (`blocks/slice_physics.py::
//! slice_profile_kernel`, built here in float64 in NumPy's order and rounded to float32 as the
//! owner's `kernel.astype("float32")`), zero padded by `K / 2` (`F.conv1d(.., padding=K // 2)`),
//! in float32 (`flat.float()`) and cast back to the image dtype; with `decimate`, every
//! `ratio = max(round(fwhm), 1)`-th plane is kept and repeated back to the axis length, and
//! `slice_profile_ratio` / `slice_profile_z_axis` are stamped. The convolution is
//! `kernels::conv::correlate1d_threads` (float64 accumulation, one rounding to float32).
//!
//! Equivalence: decimation, stamps, refusals and their messages as the owner's; the blurred
//! values at the rounding of torch's float32 `conv1d` (oneDNN accumulates the `K` products in
//! float32 in an order of its choosing; measured in the parity test), so the stage is allclose,
//! not bitwise. The kernel taps use libm's `sin`/`exp` where NumPy
//! may use SIMD ones (an ulp in float64, almost always gone after the float32 rounding). float32 and float64 images; complex (the owner
//! drops the imaginary part with a warning) and integer images raise by name. No draws.
//! Peak memory: one output image (float32 for a float64 image, plus its cast) and the line tiles.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::conv::{ExtendMode, correlate1d_threads, pairwise_sum};
use super::super::super::kernels::math::gather::identity_maps;
use super::super::super::sample::array::Array;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::crop_pad::gathered;
use super::super::stage::{Stage, StageCtx, put_computed};
use std::f64::consts::PI;

/// SLR excitation taps. They sum to 0.72, so [`profile_kernel`] scales them to unit gain.
const SLR_33: [f64; 33] = [
    -0.0014, -0.0028, -0.0027, 0.0011, 0.0083, 0.0151, 0.015, 0.0035, -0.0177, -0.0392, -0.0469,
    -0.0306, 0.0085, 0.0623, 0.1209, 0.17, 0.1908, 0.17, 0.1209, 0.0623, 0.0085, -0.0306, -0.0469,
    -0.0392, -0.0177, 0.0035, 0.015, 0.0151, 0.0083, 0.0011, -0.0027, -0.0028, -0.0014,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    SincGauss,
    Gauss,
    Slr,
}

impl Profile {
    /// The owner's profile names, in its order.
    pub const NAMES: [&'static str; 3] = ["sinc_gauss", "gauss", "shinnar_le_roux"];
    const ALL: [Profile; 3] = [Profile::SincGauss, Profile::Gauss, Profile::Slr];

    pub fn parse(name: &str) -> Option<Self> {
        Self::NAMES
            .iter()
            .position(|&n| n == name)
            .map(|i| Self::ALL[i])
    }

    /// The refusal text of a name `parse` does not know.
    pub fn unknown(name: &str) -> String {
        format!("SliceProfileTransform has no profile {name:?}")
    }
}

/// `slice_profile_kernel(kind, fwhm_voxels, length)` in float64.
pub fn profile_kernel(p: Profile, fwhm: f64, length: usize) -> Vec<f64> {
    let half = (length as f64 - 1.0) / 2.0;
    let x = || (0..length).map(move |i| i as f64 - half);
    let sigma = fwhm / (2.0 * (2.0 * 2f64.ln()).sqrt());
    let gauss = |v: f64| (-(v * v) / (2.0 * (sigma * sigma))).exp();
    match p {
        Profile::Slr => {
            let s = pairwise_sum(&SLR_33);
            SLR_33.iter().map(|v| v / s).collect()
        }
        Profile::Gauss => {
            let k: Vec<f64> = x().map(gauss).collect();
            let s = pairwise_sum(&k);
            k.iter().map(|v| v / s).collect()
        }
        Profile::SincGauss => {
            // np.sinc: y = pi * where(t == 0, 1e-20, t); sin(y) / y.
            let sinc = |t: f64| {
                let y = PI * if t == 0.0 { 1e-20 } else { t };
                y.sin() / y
            };
            let k: Vec<f64> = x().map(|v| sinc(v / fwhm.max(1e-3)) * gauss(v)).collect();
            let m = pairwise_sum(&k) / length as f64;
            let k: Vec<f64> = k.iter().map(|v| v - m).collect();
            let lo = k.iter().copied().fold(f64::INFINITY, f64::min).abs();
            let k: Vec<f64> = k.iter().map(|v| v + lo).collect();
            let s = pairwise_sum(&k);
            k.iter().map(|v| v / s).collect()
        }
    }
}

pub struct SliceProfile {
    pub profile: Profile,
    pub thickness_mm: f64,
    /// `str(slice_thickness_mm)` as given (an int prints without `.0` in the owner's message).
    pub thickness_text: String,
    /// 33 for `Slr`, as the owner's constructor sets it.
    pub kernel_length: usize,
    pub decimate: bool,
    pub z_axis: i64,
    pub keys: Vec<String>,
}

impl SliceProfile {
    fn blurred(&self, x: &Array<'_>, axis: usize, w: &[f64], t: usize) -> Result<Array<'static>> {
        let sh = x.shape().to_vec();
        let mut out = vec![0f32; x.len()];
        match x.dtype() {
            DType::F32 => {
                correlate1d_threads(
                    Some(x.view::<f32>()?),
                    &mut out,
                    &sh,
                    axis,
                    w,
                    ExtendMode::Constant(0.0),
                    t,
                )?;
                Array::owned(&sh, out)
            }
            DType::F64 => {
                let src: Vec<f32> = x.view::<f64>()?.iter().map(|&v| v as f32).collect();
                correlate1d_threads(
                    Some(&src),
                    &mut out,
                    &sh,
                    axis,
                    w,
                    ExtendMode::Constant(0.0),
                    t,
                )?;
                Array::owned(&sh, out.into_iter().map(f64::from).collect::<Vec<_>>())
            }
            d => Err(Error::Type(format!(
                "SliceProfileTransform on the plane blurs float32 or float64 images, not torch.{} \
                 (the owner drops a complex image's imaginary part and truncates integers)",
                d.name()
            ))),
        }
    }
}

/// Planes `0, r, 2r, ...` along `axis`, each repeated back to the axis length as the owner's
/// `repeat_interleave` then truncation.
fn decimated(x: &Array<'_>, axis: usize, r: usize, t: usize) -> Result<Array<'static>> {
    let sh = x.shape();
    let z = sh[axis];
    let kept = z.div_ceil(r);
    if kept == 0 {
        return Err(Error::Value(
            "SliceProfileTransform decimates an empty axis (the owner raises ZeroDivisionError)"
                .into(),
        ));
    }
    let rep = z.div_ceil(kept);
    let mut maps = identity_maps(sh);
    maps[axis] = (0..z).map(|j| ((j / rep) * r) as isize).collect();
    gathered(x, maps, &vec![0; x.itemsize()], t)
}

impl Stage for SliceProfile {
    fn apply(&self, s: &mut Subject<'_>, ctx: &mut StageCtx) -> Result<()> {
        let mut ratios: Vec<i64> = Vec::new();
        for key in &self.keys {
            if !s.contains(key) {
                continue;
            }
            let img = s.image(key)?;
            let sp = img.spacing();
            let i = self.z_axis - 1;
            let z_spacing = *(if i < 0 { sp.len() as i64 + i } else { i })
                .try_into()
                .ok()
                .and_then(|i: usize| sp.get(i))
                .ok_or_else(|| Error::Index("tuple index out of range".into()))?;
            if self.thickness_mm < z_spacing {
                return Err(Error::Value(format!(
                    "slice_thickness_mm={} is thinner than the {} mm slice spacing of {}; a \
                     profile narrower than one voxel cannot be represented, and clamping it \
                     would be silent.",
                    self.thickness_text,
                    pyrepr::float(z_spacing),
                    pyrepr::string(key)
                )));
            }
            let fwhm = self.thickness_mm / z_spacing;
            let w: Vec<f64> = profile_kernel(self.profile, fwhm, self.kernel_length)
                .into_iter()
                .map(|v| f64::from(v as f32))
                .collect();
            let x = img.data();
            let dim = x.ndim() as i64;
            if self.z_axis < 0 || self.z_axis >= dim {
                return Err(Error::Value(format!(
                    "axis {} out of bounds for tensor with {dim} dims",
                    self.z_axis
                )));
            }
            let axis = self.z_axis as usize;
            if x.shape()[axis] == 0 {
                return Err(Error::Runtime(
                    "cannot reshape tensor of 0 elements into shape [-1, 1, 0] because the \
                     unspecified dimension size -1 can be any value and is ambiguous"
                        .into(),
                ));
            }
            let mut out = self.blurred(x, axis, &w, ctx.threads)?;
            if self.decimate {
                let r = (fwhm.round_ties_even() as i64).max(1);
                if !ratios.contains(&r) {
                    ratios.push(r);
                }
                if r > 1 {
                    out = decimated(&out, axis, r as usize, ctx.threads)?;
                }
            }
            put_computed(s, key, out)?;
        }
        if ratios.is_empty() {
            return Ok(());
        }
        if ratios.len() != 1 {
            ratios.sort_unstable();
            let keys: Vec<String> = self.keys.iter().map(|k| pyrepr::string(k)).collect();
            let keys = if keys.len() == 1 {
                format!("({},)", keys[0])
            } else {
                format!("({})", keys.join(", "))
            };
            return Err(Error::Value(format!(
                "slice_profile decimated keys {keys} by different ratios {ratios:?}; their z \
                 spacings disagree"
            )));
        }
        s.insert(
            "slice_profile_ratio".into(),
            Entry::Meta(Meta::Int(ratios[0])),
        );
        s.insert(
            "slice_profile_z_axis".into(),
            Entry::Meta(Meta::Int(self.z_axis)),
        );
        s.request_sync();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Profile, profile_kernel};

    #[test]
    fn every_profile_keeps_the_intensity_of_a_uniform_volume() {
        for name in Profile::NAMES {
            let p = Profile::parse(name).unwrap();
            let gain: f64 = profile_kernel(p, 2.0, 33).iter().sum();
            assert!((gain - 1.0).abs() < 1e-12, "{name} has gain {gain}");
        }
    }
}
