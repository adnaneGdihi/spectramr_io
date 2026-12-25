//! Gradient errors on the played waveform: a delay per axis and eddy currents as a sum of
//! exponentials, `G'(t) = G(t) - sum_i a_i int_-inf^t dG/dt'(t') exp(-(t - t') / tau_i) dt'`, the
//! same on every axis, without cross terms or a B0 term.

use super::walk::Segment;
use crate::core::error::{Error, Result};

/// Pieces one axis may be cut into.
const MAX_PIECES: usize = 1 << 22;
/// Time constants after which a decayed term is dropped (e^-14 is below 1e-6).
const SETTLED: f64 = 14.0;
/// Pieces per shortest time constant.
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
        let tau = terms.iter().fold(f64::INFINITY, |m, e| m.min(e.1));
        let step = ((tau / PER_TAU * 1e12).round() as i64).max(100_000);
        let peak = shifted
            .iter()
            .fold(0.0f64, |m, p| m.max(p.2.abs()).max(p.3.abs()));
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
        let mut last = 0.0;
        let mut out = Vec::new();
        for (t0, t1, g0, g1) in spans {
            for v in &mut state {
                *v += g0 - last;
            }
            last = g1;
            let slope = (g1 - g0) / ((t1 - t0) as f64 * 1e-12);
            let g_at = |t: i64| g0 + slope * ((t - t0) as f64 * 1e-12);
            let lag = |s: &[f64]| terms.iter().zip(s).map(|(e, v)| e.0 * v).sum::<f64>();
            let mut t = t0;
            while t < t1 {
                for (v, e) in state.iter_mut().zip(&terms) {
                    if slope == 0.0 && v.abs() * e.0.abs() <= peak * (-SETTLED).exp() {
                        *v = 0.0;
                    }
                }
                let quiet = slope == 0.0 && state.iter().all(|v| *v == 0.0);
                let next = if quiet { t1 } else { (t + step).min(t1) };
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
