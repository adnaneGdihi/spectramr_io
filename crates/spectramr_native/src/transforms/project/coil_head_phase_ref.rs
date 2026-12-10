//! `CoilCombineTransform` at the head, method `phase_reference_rss`: the M4Raw coil combine
//! (`m4raw_dataset._rss_combine` with `_reference_coils`) on every k-space key the family left
//! uncombined, then the `_to_torchio_stacked` layout `(S, C, H, W)` -> `(2, H, W, S)`, as the
//! plan's float.
//!
//! - `reference` names the key the coils are read from, `(S, C, H, W)` complex: one coil per
//!   slice, chosen by `coils::kspace::reference_coils`, its one owner.
//! - A key holds `N` blocks of `S` slices, `(N S, C, H, W)` (the repetition stack: the input, then
//!   the stack's repetitions). Each block is combined with the reference's coils; the blocks are
//!   concatenated on the channel axis, `(2N, H, W, S)`.
//! - A real reference means the family combined nothing (no coil axis, or the cross-contrast route,
//!   which serves its own combine): the keys pass. A complex key beside it refuses.
//!
//! Equivalence: bitwise the family's combine before M8e (the same kernels on the same held
//! operands, the cast to float last). Peak memory: one key, its combine and its layout.

use super::super::super::coils::kspace::{phase_reference_rss, reference_coils};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::fft::FftReal;
use super::super::super::kernels::math::Real;
use super::super::super::kernels::math::elem::Elem;
use super::super::super::sample::Array;
use super::super::super::sample::Subject;
use super::super::super::sample::array::PlaneElem;
use super::super::super::sample::cast_held::as_float;
use super::super::super::sample::layout::reps_stacked;
use super::super::super::sample::precision::PrecisionPlan;
use super::coil_head::dims;
use num_complex::Complex;

/// `x` `(N S, C, H, W)` combined block by block with `refs` (one coil per slice of `s4`
/// `(S, C, H, W)`), laid out `(2N, H, W, S)` in the plan's float.
pub fn combined<T>(
    x: &Array<'_>,
    s4: [usize; 4],
    refs: &[usize],
    plan: &PrecisionPlan,
) -> Result<Array<'static>>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let [ns, c, h, w] = dims(x)?;
    let s = s4[0];
    if [c, h, w] != [s4[1], s4[2], s4[3]] || s == 0 || !ns.is_multiple_of(s) {
        return Err(Error::Value(format!(
            "phase_reference_rss: {:?} is not whole blocks of the reference's {s4:?}",
            x.shape()
        )));
    }
    let z = x.view::<Complex<T>>()?;
    let mut parts = Vec::with_capacity(2 * ns * h * w);
    for block in z.chunks_exact(s * c * h * w) {
        let k = phase_reference_rss(block, s4, refs, 1)?;
        parts.extend(reps_stacked(&k, [s, 1, h, w])?);
    }
    as_float(Array::owned(&[2 * (ns / s), h, w, s], parts)?, plan)
}

fn each<T>(
    s: &mut Subject<'_>,
    keys: &[String],
    reference: &str,
    plan: &PrecisionPlan,
) -> Result<()>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    let r = s.image(reference)?.data();
    let s4 = dims(r)?;
    let refs = reference_coils(r.view::<Complex<T>>()?, s4)?;
    for key in keys {
        if !s.contains(key) {
            continue;
        }
        let out = combined::<T>(s.image(key)?.data(), s4, &refs, plan)?;
        s.image_mut(key)?.replace_data(out)?;
    }
    Ok(())
}

/// The method on `keys` of `s`, the coils read off `reference`.
pub fn apply(
    s: &mut Subject<'_>,
    keys: &[String],
    reference: &str,
    plan: &PrecisionPlan,
) -> Result<()> {
    let dt = s.image(reference)?.data().dtype();
    if !dt.is_complex() {
        let complex = keys
            .iter()
            .filter(|k| s.contains(k))
            .find(|k| s.image(k).is_ok_and(|i| i.data().dtype().is_complex()));
        return match complex {
            Some(k) => Err(Error::Value(format!(
                "phase_reference_rss: {k:?} is complex k-space but the reference {reference:?} \
                 is already combined"
            ))),
            None => Ok(()),
        };
    }
    match dt {
        DType::C64 => each::<f32>(s, keys, reference, plan),
        DType::C128 => each::<f64>(s, keys, reference, plan),
        d => Err(Error::Unsupported(format!(
            "phase_reference_rss of {}",
            d.name()
        ))),
    }
}

#[cfg(test)]
#[path = "tests_coil_head_phase_ref.rs"]
mod tests;
