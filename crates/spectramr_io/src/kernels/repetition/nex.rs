//! The registered NEX average of one M4Raw repetition group (`nex_averaging.average_group` over
//! `_average_reps(mode="phase_aligned_mean", shifts=...)`), host side: the shifts of every
//! repetition against the first are estimated on the central window ([`register::group_shifts`]),
//! each later repetition is translated onto the first ([`shift_kspace`] by `0 - shift`, as
//! `_register_to_anchor`), then every repetition is phase-aligned onto the first and averaged
//! ([`phase_aligned_mean`]). The device twin is `backend::cuda::nex`.
//!
//! [`Registration::None`] averages the repetitions as acquired (the owner's `shifts=None`) and
//! reports zero shifts. Equivalence: shifts are the host estimator's (allclose to the owner's), the
//! translation and the mean are the `kernels::shift` and `kernels::repetition` arithmetic.
//! Peak memory: the repetitions, one translated copy per shifted repetition, and the output.

use super::super::super::core::error::{Error, Result};
use super::super::math::Real;
use super::super::shift::shift_kspace;
use super::phase_aligned_mean;
use super::register::{group_shifts, window};
use num_complex::Complex;

/// How repetitions are brought into one frame before they are averaged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Registration {
    Translation,
    None,
}

impl Registration {
    /// The owner's `VALID_NEX_REGISTRATIONS` spellings; anything else raises.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "translation" => Ok(Self::Translation),
            "none" => Ok(Self::None),
            other => Err(Error::Value(format!(
                "nex registration must be 'translation' or 'none', got {other:?}"
            ))),
        }
    }
}

/// The average of a group with what it was registered with.
pub struct Average<T> {
    pub kspace: Vec<Complex<T>>,
    /// `(dy, dx)` of each repetition against the first, in the order given.
    pub shifts: Vec<(f64, f64)>,
    /// The central slices the shifts were estimated on, `[start, stop)`.
    pub window: (usize, usize),
}

/// Checks shared by the host and device paths: at least one repetition, `shape` of four non-zero
/// extents.
pub fn check(n: usize, [s, c, h, w]: [usize; 4]) -> Result<()> {
    if n == 0 {
        return Err(Error::Value(
            "[M4Raw] _average_reps received no repetitions to average.".into(),
        ));
    }
    if s == 0 || c == 0 || h == 0 || w == 0 {
        return Err(Error::Value(format!(
            "NEX average needs a non-empty (S, C, H, W), got {:?}",
            [s, c, h, w]
        )));
    }
    Ok(())
}

/// The registered phase-aligned mean of `reps`, each `(S, C, H, W)` in `shape`.
pub fn average<T: Real>(
    reps: &[&[Complex<T>]],
    shape: [usize; 4],
    registration: Registration,
    threads: usize,
) -> Result<Average<T>> {
    check(reps.len(), shape)?;
    let [s, c, h, w] = shape;
    let slice = c * h * w;
    if let Some(bad) = reps.iter().find(|r| r.len() != s * slice) {
        return Err(Error::Value(format!(
            "NEX repetitions must all be {shape:?}, got one of {} values",
            bad.len()
        )));
    }
    let win = window(s);
    let shifts = match registration {
        Registration::None => vec![(0.0, 0.0); reps.len()],
        Registration::Translation => {
            let cut: Vec<Vec<Complex<T>>> = reps
                .iter()
                .map(|r| r[win.start * slice..win.end * slice].to_vec())
                .collect();
            group_shifts(&cut, [win.len(), c, h, w], threads)?
        }
    };
    let mut moved: Vec<Option<Vec<Complex<T>>>> = vec![None];
    for (rep, &(dy, dx)) in reps.iter().zip(&shifts).skip(1) {
        let (ty, tx) = (0.0 - dy, 0.0 - dx);
        if ty == 0.0 && tx == 0.0 {
            moved.push(None);
            continue;
        }
        let mut v = rep.to_vec();
        shift_kspace(&mut v, (h, w), ty, tx)?;
        moved.push(Some(v));
    }
    let views: Vec<&[Complex<T>]> = reps
        .iter()
        .zip(&moved)
        .map(|(r, m)| m.as_deref().unwrap_or(*r))
        .collect();
    let kspace = phase_aligned_mean(&views, h * w)?;
    Ok(Average {
        kspace,
        shifts,
        window: (win.start, win.end),
    })
}
