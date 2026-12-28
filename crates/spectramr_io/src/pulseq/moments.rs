//! The gradient moments of a program in closed form, for a player that needs no gradient nodes.
//!
//! With `G` the delayed waveform and `L_i` the lag of one eddy term (`distort`), `tau_i L_i' + L_i =
//! tau_i G'`, so the moment as played is `int G dt - sum_i a_i tau_i (G - L_i)`: exact at any time from
//! the nominal pieces, where `program_with` cuts the waveform into linear parts.

use super::distort::Gradients;
use super::events::RfUse;
use super::parse::Sequence;
use super::played::{axis_pieces, events, ps, sec};
use super::program::{Period, Program, Readout, Segment};
use super::rf_adc::{Pulses, first_adc, one_rotation, phase, sampled};
use super::walk::Segment as Piece;
use crate::core::error::Result;
use std::f64::consts::{PI, TAU};

/// Gauss-Legendre nodes on [0, 1] and their weights.
const GAUSS: [(f64, f64); 4] = [
    (0.069_431_844_202_973_71, 0.173_927_422_568_726_93),
    (0.330_009_478_207_571_9, 0.326_072_577_431_273_07),
    (0.669_990_521_792_428_1, 0.326_072_577_431_273_07),
    (0.930_568_155_797_026_3, 0.173_927_422_568_726_93),
];
/// Time constants after which a term has decayed (e^-14 is below 1e-6).
const SETTLED: f64 = 14.0;

/// Times in seconds, and at each the lag of every time constant on x, y and z.
type Lags = (Vec<f64>, Vec<Vec<[f64; 3]>>);

/// The running moment of one axis: a quadratic and one exponential per eddy term in every piece.
struct Curve {
    /// `(amplitude, tau)` of the eddy terms that are not 0.
    terms: Vec<(f64, f64)>,
    start: Vec<i64>,
    /// `[moment, gradient, slope]` at every start.
    piece: Vec<[f64; 3]>,
    /// The lag of every term at every start.
    lag: Vec<f64>,
}

impl Curve {
    fn new(nominal: &[Piece], delay_s: f64, eddy: &[(f64, f64)]) -> Self {
        let terms: Vec<_> = eddy.iter().copied().filter(|e| e.0 != 0.0).collect();
        let delay = ps(delay_s);
        let (start, piece, lag) = (vec![], vec![], vec![]);
        let mut out = Curve {
            terms,
            start,
            piece,
            lag,
        };
        let (mut at, mut moment, mut last) = (i64::MIN, 0.0, 0.0);
        let mut state = vec![0.0; out.terms.len()];
        for &(t0, t1, g0, g1) in nominal {
            let (t0, t1) = (t0 + delay, t1 + delay);
            if at != i64::MIN && t0 > at {
                out.push(at, t0, [moment, 0.0, 0.0], last, &mut state);
                last = 0.0;
            }
            let h = sec(t1 - t0);
            let slope = (g1 - g0) / h;
            out.push(t0, t1, [moment, g0, slope], last, &mut state);
            moment += 0.5 * (g0 + g1) * h;
            (at, last) = (t1, g1);
        }
        if at != i64::MIN {
            out.push(at, at, [moment, 0.0, 0.0], last, &mut state);
        }
        out
    }

    /// Adds the piece from `t0`, before which the gradient was `last`, and moves `state` to `t1`.
    fn push(&mut self, t0: i64, t1: i64, piece: [f64; 3], last: f64, state: &mut [f64]) {
        state.iter_mut().for_each(|v| *v += piece[1] - last);
        self.start.push(t0);
        self.piece.push(piece);
        self.lag.extend_from_slice(state);
        for (v, e) in state.iter_mut().zip(&self.terms) {
            *v = lagged(*v, piece[2], e.1, sec(t1 - t0));
        }
    }

    /// The moment at `t`, from piece `cursor` on, which it advances: call with rising `t`.
    fn at(&self, cursor: &mut usize, t: f64) -> f64 {
        while *cursor + 1 < self.start.len() && self.start[*cursor + 1] as f64 <= t {
            *cursor += 1;
        }
        let Some(&first) = self.start.get(*cursor).filter(|&&s| s as f64 <= t) else {
            return 0.0;
        };
        let [k, g, slope] = self.piece[*cursor];
        let u = (t - first as f64) * 1e-12;
        let n = self.terms.len();
        let mut out = k + u * (g + 0.5 * slope * u);
        for (e, &lag) in self.terms.iter().zip(&self.lag[*cursor * n..]) {
            out -= e.0 * e.1 * (g + slope * u - lagged(lag, slope, e.1, u));
        }
        out
    }
}

/// Per pulse centre of `s`, and once more as long after the last as that is after the one before: the time in
/// seconds since the first, and the lag of every time constant of `tau_s` on x, y and z (Hz/m), `int G' exp(-(t - t') /
/// tau) dt'` of the gradients as they come `delay_s` late.
pub fn lags(s: &Sequence, delay_s: [f64; 3], tau_s: &[f64]) -> Result<Lags> {
    let errors = Gradients {
        delay_s,
        eddy: tau_s.iter().map(|&t| (0.5, t)).collect(),
    };
    errors.check()?;
    let e = events(s)?;
    let mut at: Vec<i64> = e
        .pulses
        .iter()
        .map(|p| e.start[p.block] + p.center)
        .collect();
    if let [.., before, last] = at[..] {
        at.push(2 * last - before);
    }
    let mut out = vec![vec![[0.0; 3]; tau_s.len()]; at.len()];
    for a in 0..3 {
        let curve = Curve::new(
            &axis_pieces(&e, 0..s.blocks.len(), 0, a),
            delay_s[a],
            &errors.eddy,
        );
        for (&t, row) in at.iter().zip(&mut out) {
            let Some(i) = curve.start.partition_point(|&p| p <= t).checked_sub(1) else {
                continue;
            };
            let lag = &curve.lag[i * tau_s.len()..];
            for ((o, &l), &tau) in row.iter_mut().zip(lag).zip(tau_s) {
                o[a] = lagged(l, curve.piece[i][2], tau, sec(t - curve.start[i]));
            }
        }
    }
    Ok((at.iter().map(|&t| sec(t - at[0])).collect(), out))
}

/// The lag `u` seconds into a piece of `slope` that began with `lag`.
fn lagged(lag: f64, slope: f64, tau: f64, u: f64) -> f64 {
    let d = if u > 60.0 * tau {
        0.0
    } else {
        (-u / tau).exp()
    };
    lag * d + slope * tau * (1.0 - d)
}

/// `edges` sorted, with the stretches after each cut so that the exponentials stay smooth.
fn refined(mut edges: Vec<i64>, terms: &[(f64, f64)]) -> Vec<i64> {
    edges.sort_unstable();
    edges.dedup();
    if terms.is_empty() {
        return edges;
    }
    let shortest = terms.iter().fold(f64::INFINITY, |m, e| m.min(e.1));
    let longest = terms.iter().fold(0.0f64, |m, e| m.max(e.1));
    let mut out = Vec::with_capacity(3 * edges.len());
    for w in edges.windows(2) {
        out.push(w[0]);
        let (mut u, mut step) = (shortest, shortest);
        while u < SETTLED * longest && w[0] + ps(u) < w[1] {
            out.push(w[0] + ps(u));
            step *= 2.0;
            u += step;
        }
    }
    out.extend(edges.last());
    out
}

/// [`super::program_with`] without what only concomitant fields and nonlinear gradients read: the
/// periods have no nodes, the b tensors are 0 and every readout is one segment.
pub fn moments(s: &Sequence, field_t: f64, errors: &Gradients) -> Result<Program> {
    errors.check()?;
    let e = events(s)?;
    let adcs = sampled(s, &e.start, field_t, Pulses::Hard)?;
    let end = e.start[s.blocks.len()];
    let at: Vec<i64> = e
        .pulses
        .iter()
        .map(|p| e.start[p.block] + p.center)
        .collect();
    first_adc(&adcs, &at)?;
    let curves: [Curve; 3] = std::array::from_fn(|a| {
        let nominal = axis_pieces(&e, 0..s.blocks.len(), 0, a);
        Curve::new(&nominal, errors.delay_s[a], &errors.eddy)
    });
    let (mut out, mut next, mut excited) = (Program::default(), 0, 0usize);
    let mut cursor = [0usize; 3];
    let mut first = [0usize; 3];
    for (i, pulse) in e.pulses.iter().enumerate() {
        let r = &s.rf[&s.blocks[pulse.block].rf];
        one_rotation(s, r)?;
        let (t0, t1) = (at[i], at.get(i + 1).copied().unwrap_or(end));
        excited += usize::from(pulse.use_ == RfUse::Excitation);
        let mine = next..next + adcs[next..].iter().take_while(|a| a.times[0] < t1).count();
        next = mine.end;
        let base: [f64; 3] = std::array::from_fn(|a| curves[a].at(&mut cursor[a], t0 as f64));
        let begin = cursor;
        let moment = |cursor: &mut [usize; 3], t: f64| -> [f64; 3] {
            std::array::from_fn(|a| curves[a].at(&mut cursor[a], t) - base[a])
        };
        let mut edges = vec![t0, t1];
        for (c, f) in curves.iter().zip(&mut first) {
            *f += c.start[*f..].partition_point(|&t| t <= t0);
            edges.extend(c.start[*f..].iter().take_while(|&&t| t < t1));
        }
        for a in &adcs[mine.clone()] {
            a.within(t1)?;
            edges.push(a.middle());
        }
        let edges = refined(edges, &curves[0].terms);
        // `int q dt` and `4 pi^2 int |q|^2 dt` up to every edge.
        let (mut m1, mut b) = ([0.0f64; 3], 0.0);
        let mut upto = vec![(m1, b)];
        for w in edges.windows(2) {
            let h = (w[1] - w[0]) as f64;
            for (x, weight) in GAUSS {
                let q = moment(&mut cursor, w[0] as f64 + x * h);
                let dt = weight * h * 1e-12;
                (0..3).for_each(|a| m1[a] += dt * q[a]);
                b += 4e-6 * PI * PI * dt * q.iter().map(|v| v * v).sum::<f64>();
            }
            upto.push((m1, b));
        }
        for a in &adcs[mine.clone()] {
            let mid = upto[edges.partition_point(|&t| t < a.middle())];
            let mut cursor = begin;
            out.readouts.push(Readout {
                period: i,
                dwell_s: a.dwell_s,
                phase_rad: a.phase_rad,
                t_s: a.times.iter().map(|&t| sec(t - t0)).collect(),
                q: a.times
                    .iter()
                    .map(|&t| moment(&mut cursor, t as f64))
                    .collect(),
                m1: mid.0,
                b: mid.1,
                bt: [0.0; 6],
                segments: vec![Segment {
                    first: 0,
                    end: a.times.len(),
                    nodes: 0,
                    mid_s: 0.0,
                    grad: [0.0; 3],
                }],
            });
        }
        out.periods.push(Period {
            excitation: excited.saturating_sub(1),
            flip_deg: pulse.flip_deg,
            phase_rad: (pulse.phase_rad + phase(r.offset, field_t)).rem_euclid(TAU),
            dt_s: sec(t1 - t0),
            spoiled: e.spoiled_after(s, i),
            q: moment(&mut cursor, t1 as f64),
            m1,
            b,
            bt: [0.0; 6],
            nodes: vec![],
            readouts: mine,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests;
