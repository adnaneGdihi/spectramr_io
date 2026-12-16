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
use super::combine::{Combine, combine, plan};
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
    /// The central slices the shifts were estimated on, `[start, stop)`; `None` for supplied shifts.
    pub window: Option<(usize, usize)>,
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
    average_with(reps, shape, registration, &Combine::default(), threads)
}

/// [`average`] under `spec` (`_average_reps`' mode, exclusion, pair and supplied shifts). Supplied
/// shifts replace the estimate, so they need `Registration::None` and report no window.
pub fn average_with<T: Real>(
    reps: &[&[Complex<T>]],
    shape: [usize; 4],
    registration: Registration,
    spec: &Combine<'_>,
    threads: usize,
) -> Result<Average<T>> {
    check(reps.len(), shape)?;
    let [s, c, h, w] = shape;
    if let Some(bad) = reps.iter().find(|r| r.len() != s * c * h * w) {
        return Err(Error::Value(format!(
            "NEX repetitions must all be {shape:?}, got one of {} values",
            bad.len()
        )));
    }
    let plan = plan(reps.len(), spec)?;
    if spec.shifts.is_some() && registration == Registration::Translation {
        return Err(Error::Value(
            "NEX shifts were supplied, so registration must be 'none': they replace the estimate"
                .into(),
        ));
    }
    let win = window(s);
    let (shifts, window) = match (spec.shifts, registration) {
        (Some(given), _) => (given.to_vec(), None),
        (None, Registration::None) => (vec![(0.0, 0.0); reps.len()], Some((win.start, win.end))),
        (None, Registration::Translation) => {
            let slice = c * h * w;
            let cut: Vec<Vec<Complex<T>>> = reps
                .iter()
                .map(|r| r[win.start * slice..win.end * slice].to_vec())
                .collect();
            let est = group_shifts(&cut, [win.len(), c, h, w], threads)?;
            (est, Some((win.start, win.end)))
        }
    };
    let moved = Combine {
        shifts: (spec.shifts.is_some() || registration == Registration::Translation)
            .then_some(shifts.as_slice()),
        ..*spec
    };
    let kspace = combine(reps, shape, &moved, &plan, threads)?;
    Ok(Average {
        kspace,
        shifts,
        window,
    })
}
