//! The coil stage at the head of the chain: `FastMRISubjectBuilder._apply_coil_processing` on a
//! `(C, H, W, D)` array, through `coils::kspace` (the centred FFT over H and W, the coil RSS, the
//! RSS back to k-space) and `sample::layout` (re/im stacking). The axes of a `coil_plan` without
//! a legacy mode are `coil_head_axes`.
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
use super::super::super::sample::{Domain, Subject};
use super::super::stage::{Stage, StageCtx};
use super::coil_head_axes::Axes;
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

/// What the source serves the head, declared on its row: always k-space (`kspace`), always the
/// image domain (`image`: a recon head before it), or k-space unless the subject holds the named
/// image key (`by_image_key`: fastMRI, whose file without k-space serves its image under every
/// key).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Served {
    KSpace,
    Image,
    ByImageKey(String),
}

impl Served {
    pub const NAMES: [&str; 3] = ["kspace", "image", "by_image_key"];

    fn is_kspace(&self, s: &Subject<'_>) -> bool {
        match self {
            Served::KSpace => true,
            Served::Image => false,
            Served::ByImageKey(key) => !s.contains(key),
        }
    }
}

/// The head mount of `CoilCombineTransform`: the mode on each of `keys` the subject holds, in the
/// domain `served` declares. Keys over one buffer (the dataset's `input`/`target` links) are
/// processed once and get copies of that result; the domain follows the dtype served.
pub struct CoilHead {
    pub mode: HeadMode,
    pub keys: Vec<String>,
    pub served: Served,
    pub plan: PrecisionPlan,
    /// The options of `PhaseReferenceRss`; given under that mode only.
    pub phase_ref: Option<super::coil_head_phase_ref::PhaseRef>,
    /// Private stamps dividing each key's RSS under `RssImage` (`coil_head_scale`); else empty.
    pub divisors: Vec<String>,
    /// `rss_image` per coil-major group, the `[C, G]` read from this metadata (`coil_head_groups`).
    /// Never given with `divisors` (refused in `combine_spec`).
    pub layout_key: Option<String>,
}

/// What identifies an array's buffer: its address, length and dtype.
type BufferId = (usize, usize, DType);

fn buffer_id(a: &Array<'_>) -> BufferId {
    (a.bytes().as_ptr() as usize, a.nbytes(), a.dtype())
}

pub(super) fn put(s: &mut Subject<'_>, key: &str, out: Array<'static>) -> Result<()> {
    let image = s.image_mut(key)?;
    image.domain = if out.dtype().is_complex() {
        Domain::KSpace
    } else {
        Domain::Image
    };
    image.replace_data(out)
}

impl Stage for CoilHead {
    fn apply(&self, s: &mut Subject<'_>, _ctx: &mut StageCtx) -> Result<()> {
        if self.mode == HeadMode::None {
            return Ok(());
        }
        if let (HeadMode::PhaseReferenceRss, Some(p)) = (self.mode, &self.phase_ref) {
            return super::coil_head_phase_ref::apply(s, &self.keys, p, &self.plan);
        }
        let is_kspace = self.served.is_kspace(s);
        if !self.divisors.is_empty() {
            let (keys, by) = (&self.keys, &self.divisors);
            return super::coil_head_scale::apply(s, keys, by, is_kspace, &self.plan);
        }
        let layout = match &self.layout_key {
            Some(k) => Some(super::coil_head_groups::take_layout(s, k)?),
            None => None,
        };
        let mut groups: Vec<(BufferId, Vec<usize>, Vec<&str>)> = Vec::new();
        for key in self.keys.iter().filter(|k| s.contains(k)) {
            let data = s.image(key)?.data();
            let (id, shape) = (buffer_id(data), data.shape().to_vec());
            match groups
                .iter_mut()
                .find(|(i, sh, _)| *i == id && *sh == shape)
            {
                Some((_, _, keys)) => keys.push(key),
                None => groups.push((id, shape, vec![key])),
            }
        }
        for (_, _, keys) in groups {
            let a = s.image_mut(keys[0])?.take_data()?.into_owned();
            let mut out = match layout {
                Some(cg) => super::coil_head_groups::grouped(a, cg, is_kspace, &self.plan)?,
                None => apply(a, self.mode, is_kspace, &self.plan)?,
            };
            // Computed lanes write the canonical NaN (kernels/math/canon.rs); moved lanes keep theirs.
            if layout.is_some() || super::coil_head_axes::computes(self.mode) {
                out.canonical_nan();
            }
            for k in &keys[1..] {
                put(s, k, out.clone())?;
            }
            put(s, keys[0], out)?;
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "tests_coil_head.rs"]
mod tests;
#[cfg(test)]
#[path = "tests_coil_modes.rs"]
mod tests_modes;
