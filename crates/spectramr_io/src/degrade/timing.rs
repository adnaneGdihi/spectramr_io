//! When each phase-encode line of a 2-D slice is acquired, and the breathing state it sees; one
//! owner each for the catalogue's motion axes.
//!
//! - [`line_times`]: `blocks/acquisition_timing.py::line_times` for `SLICE_2D` (`ky TR`, rounded
//!   to float32 as the owner returns it). On a slice the lines are acquired in `ky` order, so
//!   `shot_index(times, H)` is `ky` itself and is not computed.
//! - [`breathing_state`]: `catalogue/motion_respiratory.py::breathing_state`, `u(t + t0 T)`
//!   clamped to `[0, 1]` in float64, for the traces `breathing` (`motion_simulation.py::
//!   respiratory_trace` with one breath per period, hysteresis 0.2, over its peak),
//!   `sinusoid` and `constant`.

use super::super::core::error::Result;
use super::super::core::names::{List, Names};
use std::f64::consts::PI;

/// `motion_simulation.RESPIRATORY_HYSTERESIS`.
const HYSTERESIS: f64 = 0.2;

/// Acquisition time (s) of each line `ky < h` of a slice: `f64(f32(ky TR))`.
pub(super) fn line_times(h: usize, tr_s: f64) -> Vec<f64> {
    (0..h).map(|ky| (ky as f64 * tr_s) as f32 as f64).collect()
}

/// Acquisition rank of each line `ky < h` of a one-partition 2-D k-space, `shot_index(times, h)`
/// of `sequence_common.ordered_line_times`: `ky` (linear), or by `|ky - h // 2|` with ties to the
/// lower `ky` (centric: `acquisition_timing._volume`'s stable argsort of the radius).
pub(super) fn line_rank(h: usize, centric: bool) -> Vec<usize> {
    let mut order: Vec<usize> = (0..h).collect();
    if centric {
        order.sort_by_key(|&ky| ky.abs_diff(h / 2));
    }
    let mut rank = vec![0; h];
    for (r, &ky) in order.iter().enumerate() {
        rank[ky] = r;
    }
    rank
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Trace {
    Breathing,
    Sinusoid,
    Constant,
}

const TRACES: Names<Trace> = Names::pairs(
    &[
        ("breathing", Trace::Breathing),
        ("constant", Trace::Constant),
        ("sinusoid", Trace::Sinusoid),
    ],
    "trace must be one of {legal}; got {name:?}",
    List::Brackets,
);

impl Trace {
    pub(super) fn parse(axis: &str, s: &str) -> Result<Self> {
        Ok(TRACES.parse_after(&format!("{axis}:"), s)?)
    }

    fn at(self, t: f64, period: f64, peak: f64) -> f64 {
        match self {
            Self::Breathing => {
                let phase = 2.0 * PI / period * t;
                let c = (phase / 2.0).cos();
                c * c * (-HYSTERESIS * phase.sin()).exp() / peak
            }
            Self::Sinusoid => 0.5 * (1.0 - (2.0 * PI * t / period).cos()),
            Self::Constant => 1.0,
        }
    }
}

/// `motion_simulation._peak_one_lobe`: the maximum of `(1 + cos φ) / 2 exp(-a sin φ)`, 50
/// Newton steps from `-a` in the owner's order.
fn peak_one_lobe(a: f64) -> f64 {
    if a == 0.0 {
        return 1.0;
    }
    let mut phi = -a;
    for _ in 0..50 {
        let g = phi.sin() + a * phi.cos() * (1.0 + phi.cos());
        let dg = phi.cos() - a * phi.sin() * (1.0 + 2.0 * phi.cos());
        phi -= g / dg;
    }
    0.5 * (1.0 + phi.cos()) * (-a * phi.sin()).exp()
}

/// `u` of every line at `times`, the trace started at `t0` (a uniform) of a period.
pub(crate) fn breathing_state(times: &[f64], trace: Trace, period: f64, t0: f64) -> Vec<f64> {
    let (origin, peak) = (t0 * period, peak_one_lobe(HYSTERESIS));
    times
        .iter()
        .map(|&t| {
            let u = trace.at(t + origin, period, peak);
            if u.is_nan() { u } else { u.clamp(0.0, 1.0) }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_breathing_trace_peaks_at_one_and_the_times_are_float32() {
        let ts: Vec<f64> = (0..40_000).map(|i| i as f64 * 1e-4).collect();
        let u = breathing_state(&ts, Trace::Breathing, 4.0, 0.0);
        let top = u.iter().cloned().fold(0.0, f64::max);
        assert!((top - 1.0).abs() < 1e-6 && u.iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(line_times(3, 0.1)[1], 0.1f32 as f64);
    }

    #[test]
    fn the_centric_rank_starts_at_the_centre_ties_to_the_lower_line() {
        assert_eq!(line_rank(5, true), [3, 1, 0, 2, 4]);
        assert_eq!(line_rank(6, true), [5, 3, 1, 0, 2, 4]);
        assert_eq!(line_rank(4, false), [0, 1, 2, 3]);
    }
}
