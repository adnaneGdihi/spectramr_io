//! `FastMRISubjectBuilder._apply_coil_processing` on a `(C, H, W, D)` array, through the crate's
//! kernels: `kernels::math::reduce::rss_threads` (the coil RSS), `kernels::fft` with
//! `Conv::Centred` (`fft2c`/`ifft2c` over H and W), `sample::layout` (re/im stacking).
//!
//! - `none` passes; `flatten` stacks `[Re c0, Im c0, ..]` in `float_dtype`.
//! - `rss`: k-space -> image -> RSS -> k-space -> `(2, H, W, D')` real. The owner hands a real
//!   RSS to `fft2c`, whose `_to_complex` reads an even slice count as interleaved re/im
//!   (`D' = D / 2`, adjacent slices fused); [`Pairing`] names that rule (`SliceInterleave`, the
//!   owner's) against a zero imaginary part (`ZeroImag`, `D' = D`). They agree when D is odd,
//!   which includes every slice record (D = 1). Image domain: RSS, `as_float`.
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

use super::super::core::dtype::DType;
use super::super::core::error::{Error, Result};
use super::super::kernels::fft::{Conv, Dir, FftReal, transform_threads};
use super::super::kernels::math::Real;
use super::super::kernels::math::reduce::{Magnitude, rss_threads};
use super::super::sample::Array;
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::{complex_to_channel_stacked, join_pairs, plane_after};
use super::super::sample::precision::PrecisionPlan;
use super::held::held;
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pairing {
    SliceInterleave,
    ZeroImag,
}

impl Pairing {
    pub fn parse(s: &str) -> Result<Pairing> {
        match s {
            "slice_interleave" => Ok(Pairing::SliceInterleave),
            "zero_imag" => Ok(Pairing::ZeroImag),
            _ => Err(Error::Value(format!(
                "rss_volume_pairing {s:?}: one of 'slice_interleave' (the owner's), 'zero_imag'"
            ))),
        }
    }
}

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
}

pub(super) fn dims(a: &Array<'_>) -> Result<[usize; 4]> {
    <[usize; 4]>::try_from(a.shape()).map_err(|_| {
        Error::Value(format!(
            "coil processing takes (C, H, W, D), got {:?}",
            a.shape()
        ))
    })
}

/// `sqrt(sum_c |x_c|^2)` over axis 0, kept as `(1, H, W, D)`.
pub(super) fn rss<M: Magnitude>(src: &[M], s: [usize; 4]) -> Result<Vec<M::R>> {
    let mut out = vec![M::R::ZERO; s[1] * s[2] * s[3]];
    rss_threads(src, &[s[0], s[1] * s[2] * s[3]], 0, &mut out, 1)?;
    Ok(out)
}

/// The centred 2-D transform over H and W of a `(C, H, W, D)` complex buffer.
pub(super) fn fft_hw<T: FftReal + Real>(
    src: &[Complex<T>],
    s: [usize; 4],
    dir: Dir,
) -> Result<Vec<Complex<T>>> {
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); src.len()];
    transform_threads(Some(src), &mut out, &s, &[1, 2], dir, Conv::Centred, 1)?;
    Ok(out)
}

pub(super) fn as_float(a: Array<'static>, plan: &PrecisionPlan) -> Result<Array<'static>> {
    let to = plan.as_float(a.dtype())?;
    held(a, to)
}

pub(super) fn one(s: [usize; 4]) -> [usize; 4] {
    [1, s[1], s[2], s[3]]
}

/// The coil RSS of complex data, an inverse FFT first when `image` asks for it.
pub(super) fn complex_rss<T: FftReal + Real>(
    z: &[Complex<T>],
    s: [usize; 4],
    image: bool,
) -> Result<Vec<T>>
where
    Complex<T>: Magnitude<R = T>,
{
    if image {
        rss(&fft_hw(z, s, Dir::Inverse)?, s)
    } else {
        rss(z, s)
    }
}

/// The real RSS `(1, H, W, D)` back in k-space: `(1, H, W, D')` complex under `pairing`.
pub(super) fn back_to_kspace<T: FftReal + Real>(
    r: Vec<T>,
    s: [usize; 4],
    pairing: Pairing,
) -> Result<(Vec<Complex<T>>, [usize; 4])> {
    let (z, d) = if pairing == Pairing::SliceInterleave && s[3].is_multiple_of(2) {
        if s[2] == 2 {
            return Err(Error::Unsupported(
                "rss with the owner's pairing on W = 2 (read as a trailing re/im pair)".into(),
            ));
        }
        let mut z = vec![Complex::new(T::ZERO, T::ZERO); r.len() / 2];
        join_pairs(&r, 1, &mut z, |v| v);
        (z, s[3] / 2)
    } else {
        let z = r.into_iter().map(|v| Complex::new(v, T::ZERO)).collect();
        (z, s[3])
    };
    let shape = [1, s[1], s[2], d];
    Ok((fft_hw(&z, shape, Dir::Forward)?, shape))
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
                DType::F32 => Array::owned(&one(s), rss(a.view::<f32>()?, s)?),
                DType::F64 => Array::owned(&one(s), rss(a.view::<f64>()?, s)?),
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
                    let (k, shape) = back_to_kspace(complex_rss(z, s, true)?, s, p)?;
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
