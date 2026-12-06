//! `FastMRISubjectBuilder._apply_coil_processing` on a `(C, H, W, D)` array, through
//! `coils::kspace` (the centred FFT over H and W, the coil RSS, the RSS back to k-space) and
//! `sample::layout` (re/im stacking).
//!
//! - `none` passes; `flatten` stacks `[Re c0, Im c0, ..]` in `float_dtype`.
//! - `rss`: k-space -> image -> RSS -> k-space -> `(2, H, W, D')` real, the even-slice rule a
//!   `coils::kspace::Pairing` (the owner's `SliceInterleave`, or `ZeroImag`). Image domain: RSS,
//!   `as_float`.
//! - `rss_image`: k-space -> image first; RSS; `as_float`. `magnitude`: RSS, dtype kept.
//! - `svd`: k-space passes (chain-owned); a complex image is RSS-collapsed, `as_float`.
//! - Real input to `rss`/`rss_image`/`magnitude` with C >= 2: an even C is `[R0, I0, ..]`
//!   (an inverse FFT first for `rss_image` on k-space), an odd C is RSS over channels.
//!
//! Equivalence: allclose. The coil sum is bitwise torch's; the square root differs by at most one
//! ulp (torch's float32 `sqrt` is not correctly rounded on the measured build, the kernel's is),
//! and the FFT paths differ by the owner's even-size sign trick against rustfft. Peak memory: the
//! input plus the FFT output plus the RSS (1/C of
//! the input), one item at a time on one thread.

use super::super::coils::kspace::{Pairing, coil_rss, image_rss, kspace_rss};
use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::reduce::Magnitude;
use super::super::sample::Array;
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::{complex_to_channel_stacked, join_pairs, plane_after};
use super::super::sample::precision::PrecisionPlan;
use super::held::held;
use super::options::Options as Opts;
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoilMode {
    None,
    Flatten,
    Svd,
    Rss(Pairing),
    RssImage,
    Magnitude,
    Plan(super::coil_plan::Plan),
}

impl CoilMode {
    pub fn parse(s: &str, pairing: Pairing) -> Result<CoilMode> {
        Ok(match s {
            "none" => CoilMode::None,
            "flatten" => CoilMode::Flatten,
            "svd" => CoilMode::Svd,
            "rss" => CoilMode::Rss(pairing),
            "rss_image" => CoilMode::RssImage,
            "magnitude" => CoilMode::Magnitude,
            _ => {
                return Err(Error::Value(format!(
                    "[COIL] Unknown coil_processing_mode: {s}. Valid modes are: 'flatten', 'rss', \
                     'rss_image', 'svd', 'magnitude'."
                )));
            }
        })
    }

    /// The universal options: `coil_processing_mode`, `rss_volume_pairing`, and under
    /// `"composable"` the plan's `coil_combine`, `coil_domain` and `coil_channels`.
    pub fn read(o: &Opts<'_>) -> Result<CoilMode> {
        let pairing = Pairing::parse(o.text("rss_volume_pairing")?)?;
        match o.text("coil_processing_mode")? {
            "composable" => {
                let (c, d) = (o.text("coil_combine")?, o.text("coil_domain")?);
                Ok(CoilMode::Plan(super::coil_plan::Plan::parse(
                    c,
                    d,
                    o.text("coil_channels")?,
                    pairing,
                )?))
            }
            mode => CoilMode::parse(mode, pairing),
        }
    }
}

pub(super) fn dims(a: &Array<'_>) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(a.shape()).map_err(|_| {
        Error::Value(format!(
            "coil processing takes (C, H, W, D), got {:?}",
            a.shape()
        ))
    })
}

pub(super) fn as_float(a: Array<'static>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let to = plan.as_float(a.dtype())?;
    held(a, to)
}

pub(super) fn one(s: [usize; 4]) -> [usize; 4] {
    [1, s[1], s[2], s[3]]
}

/// The coil RSS `(1, H, W, D)` of complex data, in the image domain when `image` asks for it.
pub(super) fn complex_rss<T: FftReal + Real>(
    z: &[Complex<T>],
    s: [usize; 4],
    image: bool,
) -> Result<Vec<T>>
where
    Complex<T>: Magnitude<R = T>,
{
    if image {
        image_rss(z, s, 1)
    } else {
        coil_rss(z, s[0], T::ZERO, 1)
    }
}

/// `[Re c0, Im c0, ..]` on axis 0 of a `(C, H, W, D)` complex buffer.
pub(super) fn stacked<T: Real + PlaneElem>(
    k: &[Complex<T>],
    s: [usize; 4],
) -> Result<Array<'static>> {
    let mut out = vec![T::ZERO; 2 * k.len()];
    let shape = complex_to_channel_stacked(k, &s, 0, &mut out)?;
    Array::owned(&shape, out)
}

pub fn apply(
    a: Array<'static>,
    mode: CoilMode,
    is_kspace: bool,
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    if let CoilMode::Plan(p) = mode {
        return super::coil_plan::apply(a, p, is_kspace, plan);
    }
    let s = dims(&a)?;
    let dt = a.dtype();
    if mode == CoilMode::None {
        return Ok(a);
    }
    if !dt.is_complex() {
        let magnitude = matches!(
            mode,
            CoilMode::Rss(_) | CoilMode::RssImage | CoilMode::Magnitude
        );
        if !magnitude || s[0] < 2 {
            return Ok(a);
        }
        if s[0] % 2 == 1 {
            let a = as_float(a, plan)?;
            return match a.dtype() {
                DType::F32 => Array::owned(&one(s), coil_rss(a.view::<f32>()?, s[0], 0.0, 1)?),
                DType::F64 => Array::owned(&one(s), coil_rss(a.view::<f64>()?, s[0], 0.0, 1)?),
                d => Err(Error::Unsupported(format!("coil RSS of {}", d.name()))),
            };
        }
        let half = [s[0] / 2, s[1], s[2], s[3]];
        let image = is_kspace && mode == CoilMode::RssImage;
        macro_rules! go {
            ($T:ty) => {{
                let src = a.view::<$T>()?;
                let mut z = vec![Complex::<$T>::new(0.0, 0.0); src.len() / 2];
                join_pairs(src, plane_after(&s, 0), &mut z, |v| v);
                Array::owned(&one(s), complex_rss(&z, half, image)?)?
            }};
        }
        let r = match dt {
            DType::F32 => go!(f32),
            DType::F64 => go!(f64),
            d => return Err(Error::Unsupported(format!("coil RSS of real {}", d.name()))),
        };
        return as_float(r, plan);
    }
    if mode == CoilMode::Flatten {
        let out = match dt {
            DType::C64 => stacked(a.view::<Complex<f32>>()?, s)?,
            _ => stacked(a.view::<Complex<f64>>()?, s)?,
        };
        let to = plan.float_dtype(out.dtype());
        return held(out, to);
    }
    if mode == CoilMode::Svd && is_kspace {
        return Ok(a);
    }
    macro_rules! go {
        ($T:ty) => {{
            let z = a.view::<Complex<$T>>()?;
            match mode {
                CoilMode::Rss(p) if is_kspace => {
                    let (k, shape) = kspace_rss(z, s, p, 1)?;
                    return stacked(&k, shape);
                }
                CoilMode::RssImage => Array::owned(&one(s), complex_rss(z, s, is_kspace)?)?,
                _ => Array::owned(&one(s), complex_rss(z, s, false)?)?,
            }
        }};
    }
    let r = match dt {
        DType::C64 => go!(f32),
        _ => go!(f64),
    };
    if mode == CoilMode::Magnitude {
        return Ok(r);
    }
    as_float(r, plan)
}
