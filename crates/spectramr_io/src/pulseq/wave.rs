//! The gradient waveform of one event as piecewise-linear pieces, in seconds from its block start.

use super::events::Grad;
use super::lines::bad;
use super::parse::Sequence;
use crate::core::error::Result;

/// `g` from `g0` at `t0` to `g1` at `t1` (Hz/m).
#[derive(Clone, Copy, Debug)]
pub(super) struct Piece {
    pub t0: f64,
    pub t1: f64,
    pub g0: f64,
    pub g1: f64,
}

fn chain(points: &[(f64, f64)]) -> Vec<Piece> {
    points
        .windows(2)
        .filter(|w| w[1].0 > w[0].0)
        .map(|w| Piece {
            t0: w[0].0,
            g0: w[0].1,
            t1: w[1].0,
            g1: w[1].1,
        })
        .collect()
}

/// The pieces of gradient `id`; `prev` is the end value of the channel's previous block (1.4 files
/// state no first value). Returns the pieces and the value at the event's end.
pub(super) fn pieces(s: &Sequence, id: u64, prev: f64) -> Result<(Vec<Piece>, f64)> {
    match s.grad[&id] {
        Grad::Trap {
            amp,
            rise,
            flat,
            fall,
            delay,
            line,
        } => {
            if rise < 0.0 || flat < 0.0 || fall < 0.0 || delay < 0.0 {
                return Err(bad(line, "trapezoid times must not be negative"));
            }
            let t1 = delay + rise;
            let t2 = t1 + flat;
            let p = [(delay, 0.0), (t1, amp), (t2, amp), (t2 + fall, 0.0)];
            Ok((chain(&p), 0.0))
        }
        Grad::Arb {
            amp,
            ends,
            shape,
            time,
            delay,
            line,
        } => {
            let w = &s.shapes[&shape];
            let g: Vec<f64> = w.iter().map(|v| v * amp).collect();
            let n = g.len();
            let raster = s.grad_raster;
            let mut points = Vec::with_capacity(n + 2);
            let end;
            if time > 0 {
                let t = &s.shapes[&(time as u64)];
                if t.windows(2).any(|w| w[1] <= w[0]) || t[0] < 0.0 {
                    return Err(bad(line, "gradient time shape is not increasing"));
                }
                points.extend(t.iter().zip(&g).map(|(t, g)| (delay + t * raster, *g)));
                end = g[n - 1];
            } else {
                let first = match ends {
                    Some((f, _)) => f,
                    None if delay == 0.0 => prev,
                    None => 0.0,
                };
                let step = if time == -1 { raster / 2.0 } else { raster };
                let offset = if time == -1 { 1.0 } else { 0.5 };
                end = match ends {
                    Some((_, l)) => l,
                    // 1.4: rebuild the raster-edge values from the centre samples.
                    None => g.iter().fold(first, |edge, c| 2.0 * c - edge),
                };
                points.push((delay, first));
                for (i, g) in g.iter().enumerate() {
                    points.push((delay + (i as f64 + offset) * step, *g));
                }
                let stop = if time == -1 { (n + 1) as f64 } else { n as f64 };
                points.push((delay + stop * step, end));
            }
            if delay < 0.0 {
                return Err(bad(line, "gradient delay must not be negative"));
            }
            Ok((chain(&points), end))
        }
    }
}
