//! The inputs of `NufftAdjointRecon`: the complex samples of a channel-stacked k-space, and the
//! scaled coordinates `(k0, k1)`. Samples are always acquisition-major (spoke-outer, the owners'
//! flattening); `kspace_layout` says how the source stores them: `acquisition_major` `(2C, A, S,
//! 1)` (ISMRMRD) or `readout_major` `(2C, S, A, 1)` (BART, readout before spoke), the latter
//! gathered through strides with no transposed copy. Coordinates come from a float32 array
//! `(..., td >= 2)` under `trajectory_key`, or are built as `masks::traj::golden_angle_radial(S,
//! A)` (`GoldenAngleTrajectory`) for a source that carries none; either is multiplied by
//! `trajectory_scale` in float32.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::masks::traj::golden_angle_radial;
use super::super::super::sample::Array;
use num_complex::Complex;

pub const NAME: &str = "NufftAdjointRecon";
type C32 = Complex<f32>;
/// The bound on one recon's images and grids: a header `matrixSize` past it is corrupt, and is
/// refused rather than aborting the worker on an allocation.
pub const MAX_RECON_BYTES: usize = 16 << 30;

/// `keys` complex64 `(C, H, W)` images, the adjoint's and Pipe-Menon's `grid_factor^2 H W` grids:
/// refused by name past [`MAX_RECON_BYTES`] or on overflow, before anything is allocated.
pub fn budget(coils: usize, (h, w): (usize, usize), keys: usize, grid_factor: usize) -> Result<()> {
    let image = coils.checked_mul(h).and_then(|v| v.checked_mul(w));
    let grid = h
        .checked_mul(w)
        .and_then(|v| v.checked_mul(grid_factor))
        .and_then(|v| v.checked_mul(grid_factor));
    let total = image
        .zip(grid)
        .and_then(|(i, g)| i.checked_mul(keys + 1)?.checked_add(g.checked_mul(2)?))
        .and_then(|v| v.checked_mul(8));
    match total {
        Some(b) if b <= MAX_RECON_BYTES => Ok(()),
        _ => Err(Error::Value(format!(
            "{NAME}: a {coils}-coil {h} x {w} recon (grid x{grid_factor}, {keys} keys) needs \
             more than the {} GiB bound: is the header's matrixSize corrupt?",
            MAX_RECON_BYTES >> 30
        ))),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    AcquisitionMajor,
    ReadoutMajor,
}

impl Layout {
    pub fn parse(s: &str) -> Result<Layout> {
        match s {
            "acquisition_major" => Ok(Layout::AcquisitionMajor),
            "readout_major" => Ok(Layout::ReadoutMajor),
            _ => Err(Error::Value(format!(
                "{NAME} kspace_layout {s:?}: one of 'acquisition_major', 'readout_major'"
            ))),
        }
    }
}

/// Where the coordinates come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Source {
    Key(String),
    GoldenAngle,
}

impl Source {
    /// `trajectory` (`key` when absent) with its `trajectory_key`: the key mode needs one, the
    /// built mode refuses one, so a source's array is never silently ignored.
    pub fn parse(mode: Option<&str>, key: Option<String>) -> Result<Source> {
        match (mode.unwrap_or("key"), key) {
            ("key", Some(k)) => Ok(Source::Key(k)),
            ("key", None) => Err(Error::Value(format!(
                "{NAME}: trajectory 'key' needs a trajectory_key"
            ))),
            ("golden_angle", None) => Ok(Source::GoldenAngle),
            ("golden_angle", Some(k)) => Err(Error::Value(format!(
                "{NAME}: trajectory 'golden_angle' builds its coordinates; trajectory_key {k:?} \
                 would be ignored"
            ))),
            (m, _) => Err(Error::Value(format!(
                "{NAME} trajectory {m:?}: one of 'key', 'golden_angle'"
            ))),
        }
    }
}

fn bad_shape(k: &Array<'_>) -> Error {
    Error::Value(format!(
        "{NAME}: k-space must be (2C, A, S, 1) or (2C, S, A, 1) re/im channels, got {:?}",
        k.shape()
    ))
}

/// The `(C, A S)` acquisition-major complex samples of `k`, the coil count and `(A, S)`.
pub fn samples(k: &Array<'_>, layout: Layout) -> Result<(Vec<C32>, usize, (usize, usize))> {
    let &[c2, d1, d2, one] = k.shape() else {
        return Err(bad_shape(k));
    };
    if one != 1 || c2 == 0 || !c2.is_multiple_of(2) {
        return Err(bad_shape(k));
    }
    let src = match k.dtype() {
        DType::F32 => k.view::<f32>()?,
        DType::F64 => {
            return Err(Error::Value(format!(
                "{NAME}: precision 'double' (float64 k-space) is refused: kernels::nufft runs \
                 in float32/complex64 only"
            )));
        }
        d => {
            return Err(Error::Value(format!(
                "{NAME}: k-space must be float32 re/im channels, got {}",
                d.name()
            )));
        }
    };
    let (a, s) = match layout {
        Layout::AcquisitionMajor => (d1, d2),
        Layout::ReadoutMajor => (d2, d1),
    };
    if a == 0 || s == 0 {
        return Err(Error::Value(format!(
            "{NAME}: k-space {:?} holds no samples ({a} acquisitions of {s}): nothing remains \
             after the discards",
            k.shape()
        )));
    }
    let p = a * s;
    let mut z = Vec::with_capacity(c2 / 2 * p);
    for pair in src.chunks_exact(2 * p) {
        let (re, im) = pair.split_at(p);
        match layout {
            Layout::AcquisitionMajor => {
                z.extend(re.iter().zip(im).map(|(&r, &i)| C32::new(r, i)));
            }
            Layout::ReadoutMajor => {
                for ai in 0..a {
                    z.extend((0..s).map(|si| C32::new(re[si * a + ai], im[si * a + ai])));
                }
            }
        }
    }
    Ok((z, c2 / 2, (a, s)))
}

/// The scaled `(k0, k1)` of a float32 trajectory array over `p` samples.
pub fn from_array(t: &Array<'_>, p: usize, scale: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    let td = t.shape().last().copied().unwrap_or(0);
    let lead: usize = t.shape().iter().rev().skip(1).product();
    if t.dtype() != DType::F32 || td < 2 || lead != p {
        return Err(Error::Value(format!(
            "{NAME}: the trajectory must be float32 (..., td >= 2) over the k-space's {p} \
             samples, got {} {:?}",
            t.dtype().name(),
            t.shape()
        )));
    }
    let v = t.view::<f32>()?;
    let k0 = v.chunks_exact(td).map(|r| r[0] * scale).collect();
    let k1 = v.chunks_exact(td).map(|r| r[1] * scale).collect();
    Ok((k0, k1))
}

/// `golden_angle_radial(S, A)` scaled: `A` spokes of `S >= 2` samples.
pub fn golden_angle((a, s): (usize, usize), scale: f32) -> Result<(Vec<f32>, Vec<f32>)> {
    if a < 1 || s < 2 {
        return Err(Error::Value(format!(
            "{NAME}: trajectory 'golden_angle' needs >= 1 spoke of >= 2 samples, got {a} of {s}"
        )));
    }
    let t = golden_angle_radial(s, a);
    let k0 = t.kx.iter().map(|&v| v * scale).collect();
    let k1 = t.ky.iter().map(|&v| v * scale).collect();
    Ok((k0, k1))
}
