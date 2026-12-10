//! How both M4Raw routes serve a k-space tensor (`m4raw`, `m4raw_cross`): the RSS phase
//! reference of an item, chosen once (`_reference_coils` of the input repetition as read, before
//! any split), the phase-referenced coil RSS with it on every served tensor, and the
//! `_to_torchio_stacked` layout `(S, C, H, W)` -> `(2C, H, W, S)` `[Re c0, Im c0, ..]`.
//!
//! The reference is chosen by `coils::kspace::reference_coils`, its one owner; this module only
//! decides which repetition it reads. Peak memory: one served tensor and its combine.

use super::super::coils::kspace::{phase_reference_rss, reference_coils};
use super::super::core::dtype::{as_bytes, cast};
use super::super::core::error::Result;
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::kernels::math::permute::permute_threads;
use super::super::sample::array::PlaneElem;
use super::m4raw_target::Reps;
use num_complex::Complex;

/// The item's RSS reference coils `(S,)` when `rss` combines a coil volume, else `None`: read off
/// the input repetition alone, so no target repetition reaches the input's phase frame.
pub(super) fn rss_refs<T>(reps: &Reps<T>, rss: bool) -> Result<Option<Vec<usize>>>
where
    T: Real + PlaneElem + 'static,
    Complex<T>: PlaneElem,
{
    match (rss, reps.coils) {
        (true, Some(_)) => reference_coils(reps.input(), reps.shape4()).map(Some),
        _ => Ok(None),
    }
}

/// `z` `(S, C, H, W)` served as `(2C, H, W, S)` reals, after the phase-referenced coil RSS (one
/// coil) with `refs` when given; with the shape served.
pub(super) fn served<T>(
    z: &[Complex<T>],
    s4: [usize; 4],
    refs: Option<&[usize]>,
) -> Result<(Vec<T>, [usize; 4])>
where
    T: FftReal + Real + PlaneElem,
    Complex<T>: Elem<R = T> + PlaneElem,
{
    match refs {
        Some(refs) => {
            let k = phase_reference_rss(z, s4, refs, 1)?;
            let s = [s4[0], 1, s4[2], s4[3]];
            Ok((reps_stacked(&k, s)?, s))
        }
        None => Ok((reps_stacked(z, s4)?, s4)),
    }
}

/// `(S, C, H, W)` (or `(S, H, W)`) complex as `(2C, H, W, S)` real `[Re c0, Im c0, ..]`: one
/// permute of the interleaved reals `(S, C, H, W, 2)` to `(C, 2, H, W, S)`.
pub(super) fn reps_stacked<T: Real + PlaneElem>(z: &[Complex<T>], s: [usize; 4]) -> Result<Vec<T>>
where
    Complex<T>: PlaneElem,
{
    let [n, c, h, w] = s;
    let reals = cast::<T>(as_bytes(z), 2 * z.len())?;
    let mut out = vec![T::ZERO; 2 * z.len()];
    permute_threads(reals, &[n, c, h, w, 2], &[1, 4, 2, 3, 0], &mut out, 1)?;
    Ok(out)
}
