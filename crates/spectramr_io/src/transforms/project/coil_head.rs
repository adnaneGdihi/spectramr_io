//! The coil stage at the head of the chain: `FastMRISubjectBuilder._apply_coil_processing` on a
//! `(C, H, W, D)` array, through `coils::kspace` (the centred FFT over H and W, the coil RSS, the
//! RSS back to k-space) and `sample::layout` (re/im stacking). The axes of a `coil_plan` without
//! a legacy mode are `coil_head_axes`; the stage over a subject's keys is `coil_head_stage`.
//!
//! - `none` passes; `flatten` stacks `[Re c0, Im c0, ..]` in `float_dtype`.
//! - `rss`: k-space -> image -> RSS -> k-space -> `(2, H, W, D')` real, the even-slice rule a
//!   `coils::kspace::Pairing` (the owner's `SliceInterleave`, or `ZeroImag`). Image domain: RSS,
//!   `as_float`.
//! - `rss_image`: k-space -> image first; RSS; `as_float`. `magnitude`: RSS, dtype kept.
//! - `svd`: k-space passes (chain-owned); a complex image is RSS-collapsed, `as_float`.
//! - `phase_reference_rss`: M4Raw's combine with the coils of the `reference` key, on the subject
//!   (`coil_head_phase_ref`).
//! - Real input to `rss`/`rss_image`/`magnitude` with C >= 2: an even C is `[R0, I0, ..]`
//!   (an inverse FFT first for `rss_image` on k-space), an odd C is RSS over channels
//!   (`RealInput::OddChannelsAreMagnitudes`).
//!
//! The legacy names are not their axes: `tests_coil_modes.rs` pins the cells where they differ.
//! Precision is the plan's (`precision: plan`), not the mid-chain mount's complex64.
//!
//! Equivalence: allclose. The coil sum is bitwise torch's; the square root differs by at most one
//! ulp (torch's float32 `sqrt` is not correctly rounded on the measured build, the kernel's is),
//! and the FFT paths differ by the owner's even-size sign trick against rustfft. Peak memory: the
//! input (the inverse FFT runs in place over it) plus the RSS (1/C of the input), one item at a
//! time on one thread.

use super::super::super::coils::kspace::{Pairing, coil_rss, image_rss_owned, rss_to_kspace};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elem::Elem;
use super::super::super::sample::Array;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::cast_held::{as_float, held};
use super::super::super::sample::layout::{channel_stacked_array, join_pairs, plane_after};
use super::super::super::sample::precision::PrecisionPlan;
use super::coil_head_axes::Axes;
pub(super) use super::coil_head_stage::put;
pub use super::coil_head_stage::{CoilHead, Served};
use num_complex::Complex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadMode {
    None,
    Flatten,
    Svd,
    Rss(Pairing),
    RssImage,
    Magnitude,
    Axes(Axes),
    /// M4Raw's combine, with the coils of a reference key (`coil_head_phase_ref`).
    PhaseReferenceRss,
}

impl HeadMode {
    pub fn parse(s: &str, pairing: Pairing) -> Result<HeadMode> {
        Ok(match s {
            "none" => HeadMode::None,
            "flatten" => HeadMode::Flatten,
            "svd" => HeadMode::Svd,
            "rss" => HeadMode::Rss(pairing),
            "rss_image" => HeadMode::RssImage,
            "magnitude" => HeadMode::Magnitude,
            "phase_reference_rss" => HeadMode::PhaseReferenceRss,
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

pub(super) fn one(s: [usize; 4]) -> [usize; 4] {
    [1, s[1], s[2], s[3]]
}

/// The coil RSS `(1, H, W, D)` of complex data, in the image domain when `image` asks for it
/// (the inverse FFT in place over `z`).
pub(super) fn complex_rss<T: FftReal + Real>(
    z: Vec<Complex<T>>,
    s: [usize; 4],
    image: bool,
) -> Result<Vec<T>>
where
    Complex<T>: Elem<R = T>,
{
    if image {
        image_rss_owned(z, s, 1, 1)
    } else {
        coil_rss(&z, s[0], T::ZERO, 1)
    }
}

/// The elements of `a` as a buffer the caller owns: moved out of an owned array, copied once
/// out of a borrowed one.
pub(super) fn owned_vec<T: PlaneElem>(a: Array<'static>) -> Result<Vec<T>> {
    let dt = a.dtype();
    let mut d = a.into_data();
    T::peek_mut(&mut d)
        .map(|c| std::mem::take(c).into_owned())
        .ok_or_else(|| Error::Type(format!("array is {}, not {}", dt.name(), T::DTYPE.name())))
}

pub fn apply(
    a: Array<'static>,
    mode: HeadMode,
    is_kspace: bool,
    plan: &PrecisionPlan,
) -> Result<Array<'static>> {
    if let HeadMode::Axes(p) = mode {
        return super::coil_head_axes::apply(a, p, is_kspace, plan);
    }
    if mode == HeadMode::PhaseReferenceRss {
        return Err(Error::Value(
            "phase_reference_rss combines a subject's keys together, not one array".into(),
        ));
    }
    let s = dims(&a)?;
    let dt = a.dtype();
    if mode == HeadMode::None {
        return Ok(a);
    }
    if !dt.is_complex() {
        let magnitude = matches!(
            mode,
            HeadMode::Rss(_) | HeadMode::RssImage | HeadMode::Magnitude
        );
        if !magnitude || s[0] < 2 {
            return Ok(a);
        }
        if s[0] % 2 == 1 {
            // A half plan sums in float32 and holds the result (the device emits the same way).
            let to = plan.float_dtype(dt);
            let a = match to {
                DType::F16 => held(a, DType::F32)?,
                _ => as_float(a, plan)?,
            };
            let r = match a.dtype() {
                DType::F32 => Array::owned(&one(s), coil_rss(a.view::<f32>()?, s[0], 0.0, 1)?),
                DType::F64 => Array::owned(&one(s), coil_rss(a.view::<f64>()?, s[0], 0.0, 1)?),
                d => Err(Error::Unsupported(format!("coil RSS of {}", d.name()))),
            }?;
            return if to == DType::F16 { held(r, to) } else { Ok(r) };
        }
        let half = [s[0] / 2, s[1], s[2], s[3]];
        let image = is_kspace && mode == HeadMode::RssImage;
        macro_rules! go {
            ($T:ty) => {{
                let src = a.view::<$T>()?;
                let mut z = vec![Complex::<$T>::new(0.0, 0.0); src.len() / 2];
                join_pairs(src, plane_after(&s, 0), &mut z, |v| v);
                Array::owned(&one(s), complex_rss(z, half, image)?)?
            }};
        }
        let r = match dt {
            DType::F32 => go!(f32),
            DType::F64 => go!(f64),
            d => return Err(Error::Unsupported(format!("coil RSS of real {}", d.name()))),
        };
        return as_float(r, plan);
    }
    if mode == HeadMode::Flatten {
        let out = match dt {
            DType::C64 => channel_stacked_array(a.view::<Complex<f32>>()?, &s)?,
            DType::C128 => channel_stacked_array(a.view::<Complex<f64>>()?, &s)?,
            d => return Err(Error::Unsupported(format!("coil flatten of {}", d.name()))),
        };
        a.keep_spare();
        let to = plan.float_dtype(out.dtype());
        return held(out, to);
    }
    if mode == HeadMode::Svd && is_kspace {
        return Ok(a);
    }
    macro_rules! go {
        ($T:ty) => {{
            let z = owned_vec::<Complex<$T>>(a)?;
            match mode {
                HeadMode::Rss(p) if is_kspace => {
                    let (k, shape) = rss_to_kspace(image_rss_owned(z, s, 1, 1)?, s, p, 1)?;
                    return channel_stacked_array(&k, &shape);
                }
                HeadMode::RssImage => Array::owned(&one(s), complex_rss(z, s, is_kspace)?)?,
                HeadMode::Rss(_) | HeadMode::Svd | HeadMode::Magnitude => {
                    Array::owned(&one(s), complex_rss(z, s, false)?)?
                }
                HeadMode::None
                | HeadMode::Flatten
                | HeadMode::Axes(_)
                | HeadMode::PhaseReferenceRss => {
                    return Err(Error::Value(format!("coil mode {mode:?} returned above")));
                }
            }
        }};
    }
    let r = match dt {
        DType::C64 => go!(f32),
        DType::C128 => go!(f64),
        d => return Err(Error::Unsupported(format!("coil RSS of {}", d.name()))),
    };
    if mode == HeadMode::Magnitude {
        return Ok(r);
    }
    as_float(r, plan)
}

#[cfg(test)]
#[path = "tests_coil_head.rs"]
mod tests;
#[cfg(test)]
#[path = "tests_coil_modes.rs"]
mod tests_modes;
