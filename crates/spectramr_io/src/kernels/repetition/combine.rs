//! The combine step of `m4raw_dataset._average_reps` over a repetition group: which repetitions
//! are kept (`exclude_index`), which one every phase is aligned onto, the three modes
//! (`complex_mean`, `phase_aligned_mean`, `rep_pair`) and the registration onto the anchor from
//! caller-supplied `shifts` (`_register_to_anchor`). Host side; the device twin is
//! `backend::cuda::nex`, which takes the same [`Plan`].
//!
//! The anchor is the excluded repetition when there is one, else the first; it is never translated.
//! Every `(slice, coil)` plane is independent, so the work is cut by plane across `threads` and each
//! plane translates, aligns and accumulates its repetitions in order: no translated copy of a
//! volume exists, and the result does not depend on `threads`.
//!
//! Deviations from the owner, both raises where it degrades silently: an `exclude_index` outside
//! the group (the owner then averages everything), and a non-finite shift.
//! Equivalence: `complex_mean` is the owner's bitwise; the aligned modes are allclose, as
//! [`phase_align`](super::phase_align) is. Peak memory: the output and one plane per thread.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par::{threads_for, try_for_each_run};
use super::super::math::Real;
use super::super::shift::{mul, shift_ramp};
use super::{canon_all, rotate, rotation, scale_by_count};
use num_complex::Complex;
use std::convert::Infallible;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    ComplexMean,
    PhaseAlignedMean,
    RepPair,
}

impl Mode {
    /// The owner's spellings; the split and same-repetition modes are not averages and raise.
    pub fn parse(s: &str) -> Result<Self> {
        match s {
            "complex_mean" => Ok(Self::ComplexMean),
            "phase_aligned_mean" => Ok(Self::PhaseAlignedMean),
            "rep_pair" => Ok(Self::RepPair),
            "same_repetition" | "r2r" | "nullspace_r2r" => Err(Error::Value(format!(
                "[M4Raw] target_mode={s:?} builds its target from the input repetition and is not an average"
            ))),
            other => Err(Error::Value(format!(
                "[M4Raw] Unknown target_mode: {other:?}. Valid: ['complex_mean', 'phase_aligned_mean', 'rep_pair']"
            ))),
        }
    }
}

/// What to combine and how: the owner's `mode`, `exclude_index`, `shifts` and `pair_position`.
#[derive(Clone, Copy, Debug)]
pub struct Combine<'a> {
    pub mode: Mode,
    pub exclude: Option<usize>,
    /// `rep_pair` only: which repetition besides the excluded one, in order, is the target.
    pub pair_position: usize,
    /// `(dy, dx)` of every repetition in one common frame; `None` leaves them as acquired.
    pub shifts: Option<&'a [(f64, f64)]>,
}

impl Default for Combine<'_> {
    fn default() -> Self {
        Combine {
            mode: Mode::PhaseAlignedMean,
            exclude: None,
            pair_position: 0,
            shifts: None,
        }
    }
}

impl<'a> Combine<'a> {
    /// The owner's spellings and indices, as a binding receives them; an unknown `mode` raises.
    pub fn parsed(
        mode: &str,
        exclude: Option<usize>,
        pair_position: usize,
        shifts: Option<&'a [(f64, f64)]>,
    ) -> Result<Self> {
        Ok(Combine {
            mode: Mode::parse(mode)?,
            exclude,
            pair_position,
            shifts,
        })
    }
}

/// The resolved group: the repetition everything is aligned and registered onto, the ones
/// combined, in order, and whether shifts are estimated and applied.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub anchor: usize,
    pub kept: Vec<usize>,
    /// The shifts are to be estimated from the data (supplied shifts replace the estimate).
    pub estimate: bool,
    /// The repetitions are translated onto the anchor: estimated or supplied shifts.
    pub register: bool,
}

/// Resolve `spec` over `n` repetitions, `estimate` being whether registration estimates shifts;
/// every refusal of the owner, and the two deviations.
pub fn plan(n: usize, spec: &Combine<'_>, estimate: bool) -> Result<Plan> {
    if n == 0 {
        return Err(Error::Value(
            "[M4Raw] _average_reps received no repetitions to average.".into(),
        ));
    }
    if let Some(e) = spec.exclude.filter(|&e| e >= n) {
        return Err(Error::Value(format!(
            "[M4Raw] exclude_index {e} is outside the {n} repetition(s)"
        )));
    }
    if let Some(s) = spec.shifts {
        if estimate {
            return Err(Error::Value(
                "NEX shifts were supplied, so registration must be 'none': they replace the estimate"
                    .into(),
            ));
        }
        if s.len() != n {
            return Err(Error::Value(format!(
                "[M4Raw] {n} repetitions but {} registration shifts.",
                s.len()
            )));
        }
        if s.iter().any(|&(y, x)| !y.is_finite() || !x.is_finite()) {
            return Err(Error::Value(
                "[M4Raw] registration shifts must be finite".into(),
            ));
        }
    }
    let (register, estimate) = (spec.shifts.is_some() || estimate, estimate);
    let others: Vec<usize> = (0..n).filter(|&i| Some(i) != spec.exclude).collect();
    if spec.mode == Mode::RepPair {
        let Some(anchor) = spec.exclude else {
            return Err(Error::Value(
                "[M4Raw] target_mode='rep_pair' needs the input repetition's index (exclude_index) so the pair never contains it.".into(),
            ));
        };
        if others.is_empty() {
            return Err(Error::Value(
                "[M4Raw] target_mode='rep_pair' needs at least one repetition besides the input."
                    .into(),
            ));
        }
        let Some(&j) = others.get(spec.pair_position) else {
            return Err(Error::Value(format!(
                "[M4Raw] rep_pair target position {} is outside the {} repetition(s) besides the input.",
                spec.pair_position,
                others.len()
            )));
        };
        return Ok(Plan {
            anchor,
            kept: vec![j],
            estimate,
            register,
        });
    }
    if others.is_empty() {
        return Err(Error::Value(
            "[M4Raw] _average_reps received no repetitions to average.".into(),
        ));
    }
    Ok(Plan {
        anchor: spec.exclude.unwrap_or(0),
        kept: others,
        estimate,
        register,
    })
}

/// The translation ramp of each kept repetition (`None`: left as acquired), indexed like `plan.kept`.
fn ramps<T: Real>(
    plan: &Plan,
    shifts: Option<&[(f64, f64)]>,
    (h, w): (usize, usize),
) -> Vec<Option<Vec<Complex<T>>>> {
    let (ay, ax) = shifts.map_or((0.0, 0.0), |s| s[plan.anchor]);
    plan.kept
        .iter()
        .map(|&j| {
            let (dy, dx) = shifts?.get(j).copied().filter(|_| j != plan.anchor)?;
            let (ty, tx) = (ay - dy, ax - dx);
            (ty != 0.0 || tx != 0.0).then(|| shift_ramp::<T>((h, w), ty, tx))
        })
        .collect()
}

/// `plane` of a repetition, translated by `ramp` into `scratch` when there is one.
fn term<'a, T: Real>(
    rep: &'a [Complex<T>],
    ramp: Option<&[Complex<T>]>,
    scratch: &'a mut [Complex<T>],
) -> &'a [Complex<T>] {
    let Some(r) = ramp else { return rep };
    for ((o, z), q) in scratch.iter_mut().zip(rep).zip(r) {
        *o = mul(*z, *q);
    }
    scratch
}

/// The combination of `reps` (each `(S, C, H, W)` in `shape`) under `plan`, on `threads`.
pub fn combine<T: Real>(
    reps: &[&[Complex<T>]],
    shape: [usize; 4],
    spec: &Combine<'_>,
    plan: &Plan,
    threads: usize,
) -> Result<Vec<Complex<T>>> {
    let [s, c, h, w] = shape;
    let (plane, total) = (h * w, s * c * h * w);
    let ramps = ramps::<T>(plan, spec.shifts, (h, w));
    let mut out = vec![Complex::new(T::ZERO, T::ZERO); total];
    let n = threads_for(total * 8, threads);
    try_for_each_run(
        &mut out,
        plane,
        n,
        |first, run| -> std::result::Result<(), Infallible> {
            let mut scratch = vec![Complex::new(T::ZERO, T::ZERO); plane];
            for (k, o) in run.chunks_exact_mut(plane).enumerate() {
                let at = (first + k) * plane..(first + k + 1) * plane;
                let anchor = &reps[plan.anchor][at.clone()];
                for (q, &j) in plan.kept.iter().enumerate() {
                    let z = term(&reps[j][at.clone()], ramps[q].as_deref(), &mut scratch);
                    let rot = (spec.mode != Mode::ComplexMean).then(|| rotation(z, anchor));
                    for (o, z) in o.iter_mut().zip(z) {
                        let a = rot.map_or(*z, |(c, s)| rotate(z, c, s));
                        *o = if q == 0 {
                            a
                        } else {
                            Complex::new(o.re + a.re, o.im + a.im)
                        };
                    }
                }
                match spec.mode {
                    Mode::RepPair => canon_all(o),
                    Mode::ComplexMean if plan.kept.len() == 1 => {}
                    _ => {
                        scale_by_count(o, plan.kept.len());
                        canon_all(o);
                    }
                }
            }
            Ok(())
        },
    )
    .unwrap_or_else(|e| match e {});
    Ok(out)
}
