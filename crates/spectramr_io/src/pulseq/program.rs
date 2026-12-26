//! The sequence as a list of periods, each an RF rotation followed by free precession up to the
//! next RF centre: what a simulator that carries every coherence plays. No event's role (its
//! `use`, labels, definitions) is read, so any order of pulses and readouts is a program.
//!
//! Moments restart at 0 at every RF centre. A pulse is one rotation at its centre; pulses that a
//! single rotation cannot stand for (a frequency offset, a phase that turns during the pulse) are
//! refused.

use super::distort::{Gradients, clip};
use super::events::RfUse;
use super::lines::bad;
use super::parse::Sequence;
use super::played::{axis_pieces, events, ps, sec};
use super::walk::{Segment as Piece, walk};
use super::{GAMMA_HZ_PER_T, Offset};
use crate::core::error::Result;
use std::f64::consts::TAU;

/// Samples that share one gradient value when the gradient changes during the readout.
const CHUNK: usize = 8;

/// A run of samples over which the gradient is taken as constant.
#[derive(Clone, Copy, Debug)]
pub struct Segment {
    pub first: usize,
    pub end: usize,
    /// Period nodes that precede the segment's centre.
    pub nodes: usize,
    pub mid_s: f64,
    /// Gradient at the centre, Hz/m.
    pub grad: [f64; 3],
}

#[derive(Clone, Debug)]
pub struct Readout {
    pub period: usize,
    pub dwell_s: f64,
    pub phase_rad: f64,
    /// From the period's RF centre.
    pub t_s: Vec<f64>,
    /// Gradient moment since the period's RF centre, cycles/m.
    pub q: Vec<[f64; 3]>,
    /// `int q dt` and `4 pi^2 int |q|^2 dt` (s/mm^2) up to the middle sample.
    pub m1: [f64; 3],
    pub b: f64,
    /// The tensor of `b`: `[xx, yy, zz, xy, xz, yz]`.
    pub bt: [f64; 6],
    pub segments: Vec<Segment>,
}

#[derive(Clone, Debug)]
pub struct Period {
    /// The excitation (from 0) this period follows; pulses before the first one count as 0.
    pub excitation: usize,
    pub flip_deg: f64,
    pub phase_rad: f64,
    pub dt_s: f64,
    pub q: [f64; 3],
    pub m1: [f64; 3],
    pub b: f64,
    pub bt: [f64; 6],
    /// `[seconds, gx, gy, gz]` (Hz/m): the gradient's quadrature nodes in time order.
    pub nodes: Vec<[f64; 4]>,
    /// The readouts played in it.
    pub readouts: std::ops::Range<usize>,
}

#[derive(Clone, Debug, Default)]
pub struct Program {
    pub periods: Vec<Period>,
    pub readouts: Vec<Readout>,
}

impl Program {
    pub fn samples(&self) -> usize {
        self.readouts.iter().map(|r| r.t_s.len()).sum()
    }
}

fn phase(o: Offset, field_t: f64) -> f64 {
    o.rad + o.phase_ppm * 1e-6 * GAMMA_HZ_PER_T * field_t
}

fn no_frequency(o: Offset, line: usize, what: &str) -> Result<()> {
    if o.hz != 0.0 || o.freq_ppm != 0.0 {
        return Err(bad(
            line,
            format!("{what} has a frequency offset, which the sequence engine does not model"),
        ));
    }
    Ok(())
}

fn gradient(axes: &[Vec<Piece>; 3], t: f64) -> [f64; 3] {
    std::array::from_fn(|a| {
        let list = &axes[a];
        let i = list.partition_point(|p| (p.1 as f64) < t);
        match list.get(i) {
            Some(&(t0, t1, g0, g1)) if t0 as f64 <= t => {
                g0 + (g1 - g0) * ((t - t0 as f64) / (t1 - t0) as f64)
            }
            _ => 0.0,
        }
    })
}

/// Appends the two-point Gauss nodes of `p..q`, exact for a quantity quadratic in the gradient.
fn nodes(out: &mut Vec<[f64; 4]>, axes: &[Vec<Piece>; 3], p: i64, q: i64) {
    let (mid, half) = (0.5 * (p + q) as f64, 0.5 * (q - p) as f64);
    for s in [-1.0, 1.0] {
        let g = gradient(axes, mid + s * half / 3f64.sqrt());
        if g == [0.0; 3] {
            continue;
        }
        match out.last_mut() {
            Some(n) if n[1..] == g => n[0] += half * 1e-12,
            _ => out.push([half * 1e-12, g[0], g[1], g[2]]),
        }
    }
}

struct Sampled {
    times: Vec<i64>,
    dwell_s: f64,
    phase_rad: f64,
    line: usize,
}

fn sampled(s: &Sequence, start: &[i64], field_t: f64) -> Result<Vec<Sampled>> {
    let mut out = Vec::new();
    for (i, b) in s.blocks.iter().enumerate().filter(|(_, b)| b.adc != 0) {
        let a = &s.adc[&b.adc];
        no_frequency(a.offset, a.line, "the ADC")?;
        if a.phase_shape != 0 {
            return Err(bad(a.line, "an ADC phase shape is not modelled"));
        }
        out.push(Sampled {
            times: (0..a.n)
                .map(|n| start[i] + ps(a.delay_s + a.dwell_s * (n as f64 + 0.5)))
                .collect(),
            dwell_s: a.dwell_s,
            phase_rad: phase(a.offset, field_t),
            line: b.line,
        });
    }
    Ok(out)
}

/// The program of `s` on a scanner of `field_t`, which only scales ppm phase offsets.
pub fn program(s: &Sequence, field_t: f64) -> Result<Program> {
    program_with(s, field_t, &Gradients::default())
}

/// [`program`] with the gradients as `errors` play them.
pub fn program_with(s: &Sequence, field_t: f64, errors: &Gradients) -> Result<Program> {
    errors.check()?;
    let e = events(s)?;
    let adcs = sampled(s, &e.start, field_t)?;
    let end = e.start[s.blocks.len()];
    let at: Vec<i64> = e
        .pulses
        .iter()
        .map(|p| e.start[p.block] + p.center)
        .collect();
    if let Some(a) = adcs.first()
        && at.first().is_none_or(|&t| a.times[0] <= t)
    {
        return Err(bad(a.line, "an ADC precedes the first RF pulse"));
    }
    let distorted: Option<[Vec<Piece>; 3]> = if errors.is_zero() {
        None
    } else {
        let mut all: [Vec<Piece>; 3] = Default::default();
        for (a, out) in all.iter_mut().enumerate() {
            let nominal = axis_pieces(&e, 0..s.blocks.len(), 0, a);
            *out = errors.played(a, &nominal, end)?;
        }
        Some(all)
    };
    let mut out = Program::default();
    let mut next = 0;
    let mut excited = 0usize;
    for (i, pulse) in e.pulses.iter().enumerate() {
        let r = &s.rf[&s.blocks[pulse.block].rf];
        no_frequency(r.offset, r.line, "the RF pulse")?;
        if r.phase != 0
            && s.shapes[&r.phase].iter().any(|v| {
                let turn = (v * 2.0).rem_euclid(1.0);
                turn.min(1.0 - turn) > 1e-3
            })
        {
            return Err(bad(
                r.line,
                "an RF phase that turns during the pulse (adiabatic or multiband) is not modelled",
            ));
        }
        let (t0, t1) = (at[i], at.get(i + 1).copied().unwrap_or(end));
        let last = e.pulses.get(i + 1).map_or(s.blocks.len(), |q| q.block + 1);
        excited += usize::from(pulse.use_ == RfUse::Excitation);
        let axes: [Vec<_>; 3] = std::array::from_fn(|a| match &distorted {
            None => axis_pieces(&e, pulse.block..last, t0, a),
            Some(all) => clip(&all[a], t0, t1),
        });
        let mine = next..next + adcs[next..].iter().take_while(|a| a.times[0] < t1).count();
        next = mine.end;
        let mut edges = vec![0, t1 - t0];
        edges.extend(axes.iter().flatten().flat_map(|p| [p.0, p.1]));
        let mut points = edges.clone();
        let mut cuts = Vec::new();
        for a in &adcs[mine.clone()] {
            let (lo, hi) = (a.times[0] - t0, a.times[a.times.len() - 1] - t0);
            if hi >= t1 - t0 {
                return Err(bad(a.line, "an ADC straddles an RF pulse"));
            }
            points.extend(a.times.iter().map(|t| t - t0));
            let g = gradient(&axes, lo as f64 + 0.5);
            let steady = edges.iter().all(|&t| {
                t <= lo || t >= hi || {
                    let v = gradient(&axes, t as f64);
                    (0..3).all(|j| (v[j] - g[j]).abs() <= 1e-9 * g[j].abs())
                }
            }) && gradient(&axes, hi as f64 - 0.5)
                .iter()
                .zip(g)
                .all(|(a, b)| (a - b).abs() <= 1e-9 * b.abs());
            let chunk = if steady { a.times.len() } else { CHUNK };
            for first in (0..a.times.len()).step_by(chunk) {
                let stop = (first + chunk).min(a.times.len());
                cuts.push((first, stop, (a.times[first] + a.times[stop - 1]) / 2 - t0));
            }
        }
        edges.extend(cuts.iter().map(|c| c.2));
        for p in [&mut points, &mut edges] {
            p.retain(|&t| t >= 0 && t <= t1 - t0);
            p.sort_unstable();
            p.dedup();
        }
        let w = walk(&points, &axes, &[]);
        let trace = |j: usize| (0..3).map(|a| w.b[j][a][a]).sum::<f64>();
        let tensor = |j: usize| {
            let t = &w.b[j];
            [t[0][0], t[1][1], t[2][2], t[0][1], t[0][2], t[1][2]]
        };
        let index = |t: i64| points.partition_point(|&x| x < t);
        let mut list = Vec::new();
        let mut cut = 0;
        let mut segments = Vec::with_capacity(cuts.len());
        for e in edges.windows(2) {
            while cut < cuts.len() && cuts[cut].2 == e[0] {
                let (first, end, mid) = cuts[cut];
                segments.push(Segment {
                    first,
                    end,
                    nodes: list.len(),
                    mid_s: sec(mid),
                    grad: gradient(&axes, mid as f64),
                });
                // A later node must not extend one that this cut already counted.
                list.push([0.0; 4]);
                cut += 1;
            }
            nodes(&mut list, &axes, e[0], e[1]);
        }
        let mut segments = segments.into_iter();
        for a in &adcs[mine.clone()] {
            let j: Vec<usize> = a.times.iter().map(|&t| index(t - t0)).collect();
            let mid = j[j.len() / 2];
            let mut own = Vec::new();
            while own.last().is_none_or(|s: &Segment| s.end < j.len()) {
                own.extend(segments.next());
            }
            out.readouts.push(Readout {
                period: i,
                dwell_s: a.dwell_s,
                phase_rad: a.phase_rad,
                t_s: a.times.iter().map(|&t| sec(t - t0)).collect(),
                q: j.iter().map(|&j| w.k[j]).collect(),
                m1: w.m1[mid],
                b: trace(mid),
                bt: tensor(mid),
                segments: own,
            });
        }
        let z = points.len() - 1;
        out.periods.push(Period {
            excitation: excited.saturating_sub(1),
            flip_deg: pulse.flip_deg,
            phase_rad: (pulse.phase_rad + phase(r.offset, field_t)).rem_euclid(TAU),
            dt_s: sec(t1 - t0),
            q: w.k[z],
            m1: w.m1[z],
            b: trace(z),
            bt: tensor(z),
            nodes: list,
            readouts: mine,
        });
    }
    Ok(out)
}
