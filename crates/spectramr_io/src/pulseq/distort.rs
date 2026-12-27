//! Gradient errors on the played waveform: a delay per axis and eddy currents as a sum of
//! exponentials, `G'(t) = G(t) - sum_i a_i int_-inf^t dG/dt'(t') exp(-(t - t') / tau_i) dt'`, the
//! same on every axis, without cross terms or a B0 term.

use super::walk::Segment;
use crate::core::error::{Error, Result};

/// Pieces one axis may be cut into.
const MAX_PIECES: usize = 1 << 22;
/// Time constants without a change of the gradient after which a term is dropped (e^-14 is below 1e-6).
const SETTLED: f64 = 14.0;
/// Pieces per shortest time constant of the terms that are not dropped.
const PER_TAU: f64 = 24.0;

#[derive(Clone, Debug, Default)]
pub struct Gradients {
    /// Delay of the x, y and z gradients against RF and ADC, seconds.
    pub delay_s: [f64; 3],
    /// `(amplitude, tau in seconds)`.
    pub eddy: Vec<(f64, f64)>,
}

impl Gradients {
    pub fn check(&self) -> Result<()> {
        if self
            .delay_s
            .iter()
            .any(|d| d.abs().is_nan() || d.abs() > 1e-2)
        {
            return Err(Error::Value(
                "play: a gradient delay must be finite and within 10 ms".into(),
            ));
        }
        if self
            .eddy
            .iter()
            .any(|&(a, t)| !(a.abs() < 1.0 && (1e-6..=10.0).contains(&t)))
        {
            return Err(Error::Value(
                "play: an eddy term needs |amplitude| < 1 and tau from 1 us to 10 s".into(),
            ));
        }
        Ok(())
    }

    pub fn is_zero(&self) -> bool {
        self.delay_s == [0.0; 3] && self.eddy.iter().all(|e| e.0 == 0.0)
    }

    /// The played pieces of `axis` from the nominal ones (sorted, apart from gaps of zero).
    pub(super) fn played(
        &self,
        axis: usize,
        nominal: &[Segment],
        end: i64,
    ) -> Result<Vec<Segment>> {
        let delay = super::played::ps(self.delay_s[axis]);
        let shifted: Vec<Segment> = nominal
            .iter()
            .map(|&(t0, t1, g0, g1)| (t0 + delay, t1 + delay, g0, g1))
            .collect();
        let terms: Vec<(f64, f64)> = self.eddy.iter().copied().filter(|e| e.0 != 0.0).collect();
        if terms.is_empty() {
            return Ok(shifted);
        }
        let mut spans = Vec::with_capacity(2 * shifted.len() + 1);
        let mut at = shifted.first().map_or(0, |p| p.0.min(0));
        for &p in &shifted {
            if p.0 > at {
                spans.push((at, p.0, 0.0, 0.0));
            }
            spans.push(p);
            at = p.1;
        }
        if end > at {
            spans.push((at, end, 0.0, 0.0));
        }
        let mut state = vec![0.0f64; terms.len()];
        // By the time since the last change, not by its size: a slow lag that passes near 0 still adds
        // up to a moment, in every repetition.
        let (mut last, mut changed) = (0.0, 0);
        let mut out = Vec::new();
        for (t0, t1, g0, g1) in spans {
            for v in &mut state {
                *v += g0 - last;
            }
            let slope = (g1 - g0) / ((t1 - t0) as f64 * 1e-12);
            if g0 != last {
                changed = t0;
            }
            if slope != 0.0 {
                changed = t1;
            }
            last = g1;
            let g_at = |t: i64| g0 + slope * ((t - t0) as f64 * 1e-12);
            let lag = |s: &[f64]| terms.iter().zip(s).map(|(e, v)| e.0 * v).sum::<f64>();
            let mut t = t0;
            while t < t1 {
                for (v, e) in state.iter_mut().zip(&terms) {
                    if slope == 0.0 && (t - changed) as f64 * 1e-12 >= SETTLED * e.1 {
                        *v = 0.0;
                    }
                }
                let alive = terms
                    .iter()
                    .zip(&state)
                    .filter(|(_, v)| slope != 0.0 || **v != 0.0);
                let tau = alive.fold(f64::INFINITY, |m, (e, _)| m.min(e.1));
                let step = ((tau / PER_TAU * 1e12).round() as i64).max(100_000);
                let next = t.saturating_add(step).min(t1);
                let h = (next - t) as f64 * 1e-12;
                let start = g_at(t) - lag(&state);
                for (v, e) in state.iter_mut().zip(&terms) {
                    let d = (-h / e.1).exp();
                    *v = *v * d + slope * e.1 * (1.0 - d);
                }
                out.push((t, next, start, g_at(next) - lag(&state)));
                t = next;
                if out.len() > MAX_PIECES {
                    return Err(Error::Value(format!(
                        "play: the eddy terms need more than {MAX_PIECES} gradient pieces; \
                         raise the shortest tau"
                    )));
                }
            }
        }
        Ok(out)
    }
}

/// The part of `pieces` inside `(t0, t1)`, counted from `t0`.
pub(super) fn clip(pieces: &[Segment], t0: i64, t1: i64) -> Vec<Segment> {
    let first = pieces.partition_point(|p| p.1 <= t0);
    pieces[first..]
        .iter()
        .take_while(|p| p.0 < t1)
        .map(|&(a, b, g0, g1)| {
            let at = |t: i64| g0 + (g1 - g0) * ((t - a) as f64 / (b - a) as f64);
            let (lo, hi) = (a.max(t0), b.min(t1));
            (lo - t0, hi - t0, at(lo), at(hi))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    const PEAK: f64 = 1e6;
    /// A repetition: two lobes of no area in sum, then rest.
    const LOBES: [Segment; 6] = [
        (0, 100, 0.0, PEAK),
        (100, 500, PEAK, PEAK),
        (500, 600, PEAK, 0.0),
        (600, 700, 0.0, -PEAK),
        (700, 1100, -PEAK, -PEAK),
        (1100, 1200, -PEAK, 0.0),
    ];
    const US: i64 = 1_000_000;

    fn train(repetitions: i64, tr_us: i64) -> (Vec<Segment>, i64) {
        let one = |k: i64| {
            LOBES.map(|(a, b, g0, g1)| ((a + k * tr_us) * US, (b + k * tr_us) * US, g0, g1))
        };
        (
            (0..repetitions).flat_map(one).collect(),
            repetitions * tr_us * US,
        )
    }

    /// The moment of all of `pieces`.
    fn moment(pieces: &[Segment]) -> f64 {
        let area = |p: &Segment| 0.5 * (p.2 + p.3) * (p.1 - p.0) as f64 * 1e-12;
        pieces.iter().map(area).sum()
    }

    fn played(nominal: &[Segment], end: i64, eddy: &[(f64, f64)]) -> Vec<Segment> {
        let errors = Gradients {
            delay_s: [0.0; 3],
            eddy: eddy.to_vec(),
        };
        errors.played(0, nominal, end).unwrap()
    }

    /// The lag at `t` as the sum over every ramp before it, without a recursion.
    fn lag(nominal: &[Segment], t: f64, tau: f64) -> f64 {
        let past = |at: i64| (-(t - at as f64) * 1e-12 / tau).exp();
        nominal
            .iter()
            .filter(|p| p.2 != p.3 && p.1 as f64 <= t)
            .map(|p| (p.3 - p.2) / ((p.1 - p.0) as f64 * 1e-12) * tau * (past(p.1) - past(p.0)))
            .sum()
    }

    #[test]
    fn a_slow_lag_that_passes_near_zero_stays() {
        let tau = 0.1;
        let (nominal, end) = train(200, 8000);
        let mut per_amplitude = vec![];
        for a in [0.001, 0.01, 0.03, 0.05] {
            let got = played(&nominal, end, &[(a, tau)]);
            let worst = got
                .iter()
                .filter(|p| p.1 % (8000 * US) == 0)
                .map(|p| (-p.3 / a - lag(&nominal, p.1 as f64, tau)).abs())
                .fold(0.0, f64::max);
            let size = lag(&nominal, end as f64, tau).abs();
            assert!(
                size > 1e-5 * PEAK && worst < 1e-6 * size,
                "{a}: {worst} of {size}"
            );
            per_amplitude.push(moment(&got) / a);
        }
        for m in &per_amplitude {
            assert!(
                (m / per_amplitude[3] - 1.0).abs() < 1e-6,
                "{per_amplitude:?}"
            );
        }
    }

    #[test]
    fn a_settled_term_is_dropped_and_wakes_again() {
        let tau = 2e-4;
        let (nominal, end) = train(3, 50_000);
        let got = played(&nominal, end, &[(0.05, tau)]);
        let long: Vec<_> = got.iter().filter(|p| p.1 - p.0 > 40_000 * US).collect();
        assert_eq!(long.len(), 3);
        assert!(long.iter().all(|p| p.2 == 0.0 && p.3 == 0.0));
        // Pieces of a repetition: 1.2 ms of lobes and 14 time constants of 24 pieces each.
        assert!(got.len() < 3 * (150 + 14 * 24 + 10), "{}", got.len());
        for k in 0..3 {
            let start = (k * 50_000 + 1300) * US;
            let p = got.iter().find(|p| p.1 >= start).unwrap();
            let want = -0.05 * lag(&nominal, p.1 as f64, tau);
            assert!((p.3 / want - 1.0).abs() < 1e-9, "{k}: {} {want}", p.3);
        }
    }

    #[test]
    fn a_fast_term_that_is_gone_does_not_set_the_step() {
        let eddy = [(0.02, 1e-3), (0.01, 0.1)];
        let (nominal, end) = train(3, 4_000_000);
        let got = played(&nominal, end, &eddy);
        // Both terms at the fast one's step would take 24 pieces a ms for 1400 ms.
        assert!(got.len() < 3 * (30 + 3 * 14 * 24), "{}", got.len());
        for k in 0..3 {
            for ms in [2, 10, 50, 300] {
                let p = got
                    .iter()
                    .find(|p| p.1 >= (k * 4000 + ms) * 1000 * US)
                    .unwrap();
                let want: f64 = eddy
                    .iter()
                    .map(|e| e.0 * lag(&nominal, p.1 as f64, e.1))
                    .sum();
                assert!((p.3 + want).abs() < 1e-8 * PEAK, "{k} {ms}: {} {want}", p.3);
            }
        }
    }
}
