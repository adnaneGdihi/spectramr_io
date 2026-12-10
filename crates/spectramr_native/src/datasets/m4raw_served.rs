//! How the cross-contrast route serves a k-space tensor (`m4raw_cross`): the RSS phase reference
//! of a side, chosen once (`_reference_coils` of its input repetition), the phase-referenced coil
//! RSS with it on every served tensor, and the `_to_torchio_stacked` layout
//! (`sample::layout::reps_stacked`). The single-contrast route defers its combine to the row's coil
//! head (`transforms::project::coil_head_phase_ref`).
//!
//! The reference is chosen by `coils::kspace::reference_coils`, its one owner; this module only
//! decides which repetition it reads. Peak memory: one served tensor and its combine.

use super::super::coils::kspace::{phase_reference_rss, reference_coils};
use super::super::core::error::Result;
use super::super::kernels::fft::FftReal;
use super::super::kernels::math::Real;
use super::super::kernels::math::elem::Elem;
use super::super::sample::array::PlaneElem;
use super::super::sample::layout::reps_stacked;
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
