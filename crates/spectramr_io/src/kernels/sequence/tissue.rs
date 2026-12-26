//! What every readout sees of a few tissues, for a player that sums the cells of a tissue itself.
//!
//! The states of a cell depend on its relaxation, diffusion and flip angle, not on its place. So an
//! object of a few tissues needs the graph once per tissue. The graph is that of the sequence as
//! written: gradient errors and a moving object change where a coherence lies, `k` and a phase, which
//! are carried along its routes ([`super::places`]).
//!
//! `k` is in the frame of the object: in a pose `(R, d)` a moment `q` adds `R^T q` and `q.d` turns.

use super::graph::{Graph, b_value};
use super::lanes::{LANES, carry, rotate};
use super::places::Places;
use super::reach::{Bounds, Reach, Rule, Seen};
use super::{C32, Grid, Layer, Poses, Turns, combinable};
use crate::core::error::{Error, Result};
use crate::pulseq::Program;
use std::f64::consts::{FRAC_PI_2, TAU};

/// The weakest coherences of a readout that together add less than this share of the largest signal of
/// any are left out.
const FAINT: f64 = 3e-5;

/// The amplitude (of the equilibrium) times radians that one place may stand in for another.
const SPLIT: f64 = 2e-6;

/// One value per tissue; `mass` is the proton density of its cells times their coil sensitivity.
pub struct Tissues<'a> {
    pub t1_s: &'a [f64],
    pub t2_s: &'a [f64],
    pub adc: &'a [f64],
    pub b1: &'a [f64],
    pub mass: &'a [f64],
}

/// A coherence that a readout sees, at the RF centre before it.
#[derive(Clone, Copy, Debug)]
pub struct Coherence {
    pub readout: usize,
    /// `[kx, ky, kz, turns]`: the signal of a cell at `r` has the phase `-2 pi (k.r + turns)`.
    pub k: [f64; 4],
    pub tau: f64,
}

pub struct Table {
    pub seen: Vec<Coherence>,
    /// `(coherence, pose)`: the share of `tau` dephased in every pose; empty for one pose.
    pub past: Vec<f64>,
    /// `(coherence, tissue)`, referred to the receiver's phase, without the decay of the readout.
    pub amp: Vec<C32>,
    /// The largest amplitude taken to lie where it does not, times the radians it is off.
    pub merged: f64,
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    (0..3).map(|i| a[i] * b[i]).sum()
}

fn vector(k: [f64; 4]) -> [f64; 3] {
    [k[0], k[1], k[2]]
}

/// The coherences every readout of `p` sees of `tissues`, by the routes of `graph`, which may be that
/// of the same sequence without gradient errors. `layers` are the bins of a slice profile.
/// `as_written` says that `p` has none.
#[allow(clippy::too_many_arguments)]
pub fn tabulate(
    p: &Program,
    graph: &Graph,
    grid: &Grid,
    poses: &Poses,
    layers: &[Layer],
    tissues: &Tissues<'_>,
    reach: &Reach,
    as_written: bool,
) -> Result<Table> {
    poses.check(p)?;
    let nt = tissues.t1_s.len();
    let all = [tissues.t2_s, tissues.adc, tissues.b1, tissues.mass];
    if nt == 0 || all.iter().any(|v| v.len() != nt) || graph.routes.len() != p.periods.len() {
        return Err(Error::Value(
            "tabulate: the tissues or the graph do not fit the sequence".into(),
        ));
    }
    if !layers.is_empty() && !combinable(p, grid) {
        return Err(Error::Value(
            "play by tissue: a slice profile with kz changing during a readout is not in it; use \
             method='cells'"
                .into(),
        ));
    }
    // Lanes: the tissues of every layer, filled up to a whole number of vectors.
    let used = nt * layers.len().max(1);
    let w = used.next_multiple_of(LANES);
    let lane = |v: &[f64]| -> Vec<f64> { (0..w).map(|l| v[l.min(used - 1) % nt]).collect() };
    let (t1, t2, b1) = (lane(tissues.t1_s), lane(tissues.t2_s), lane(tissues.b1));
    let adc: Vec<f32> = lane(tissues.adc).iter().map(|v| *v as f32).collect();
    let size = 6 * w;
    let mut amp = vec![0f32; size];
    amp[4 * w..5 * w].fill(1.0);
    let mut next = vec![];
    // The dephasing times in every pose matter for an object that moves.
    let np = if poses.count() > 1 { poses.count() } else { 0 };
    let rule = Rule {
        split: SPLIT,
        rest_apart: false,
    };
    let mut places = Places::new(np, rule);
    let turns = poses.turns() != Turns::None;
    let written = as_written && poses.poses.is_empty();
    let mut turn: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; w]);
    let mut decay = [vec![0f32; w], vec![0f32; w]];
    let mut timing = f64::NAN;
    let mut out = Table {
        seen: vec![],
        past: vec![],
        amp: vec![],
        merged: 0.0,
    };
    let mut bound = vec![];
    let (mut hops, mut sizes) = (vec![], vec![]);
    let least = |v: &[f64]| v.iter().fold(f64::INFINITY, |m, v| m.min(*v));
    let most = |v: &[f32]| f64::from(v.iter().fold(0f32, |m, v| m.max(*v)));
    for (i, period) in p.periods.iter().enumerate() {
        let pose = poses.of(period).and_then(|n| poses.current(n));
        // A moment in the object's frame, and the turns that the object's shift adds.
        let seen_by = |q: [f64; 3]| match pose {
            Some(p) => (p.turned(q), dot(q, p.d)),
            None => (q, 0.0),
        };
        for l in 0..w {
            let factor = layers.get(l / nt).map_or(1.0, |v| v.flips[i]);
            let (s, c) = (period.flip_deg * factor * b1[l]).to_radians().sin_cos();
            turn[0][l] = (0.5 * (1.0 + c)) as f32;
            turn[1][l] = (0.5 * (1.0 - c)) as f32;
            turn[2][l] = s as f32;
        }
        rotate(&mut amp, &turn, period.phase_rad, &mut sizes);
        for r in period.readouts.clone() {
            let read = &p.readouts[r];
            let (m1, _) = seen_by(read.m1);
            let kz = read.q.first().map_or(0.0, |q| q[2]);
            let demodulate = FRAC_PI_2 - read.phase_rad;
            let q: Vec<[f64; 3]> = read.q.iter().map(|&q| seen_by(q).0).collect();
            let seen = graph.seen[r].iter().flat_map(|s| {
                let own = places.of(s.state as usize, usize::from(s.from));
                own.into_iter().map(move |v| (s, v))
            });
            for (s, (place, slot, at, past)) in seen {
                let mid = read.t_s[read.t_s.len() / 2];
                let b = b_value(vector(at), mid, m1, read.b);
                let row = &amp[place * size + 2 * slot * w..][..2 * w];
                let mut sum = vec![num_complex::Complex::<f64>::default(); nt];
                for l in 0..used {
                    let half = layers.get(l / nt).map_or(0.0, |v| v.mirror_mm * 1e-3);
                    let share = match half > 0.0 {
                        true => 2.0 * (TAU * (at[2] + kz) * half).cos(),
                        false => 1.0,
                    };
                    let left = share * (-b * f64::from(adc[l])).exp();
                    sum[l % nt].re += left * f64::from(row[l]);
                    sum[l % nt].im += left * f64::from(row[w + l]);
                }
                let turned = num_complex::Complex::from_polar(1.0, demodulate);
                let depth = match turns {
                    false => grid.response([0.0, 0.0, at[2] + kz]).abs(),
                    true => q
                        .iter()
                        .map(|q| grid.response(std::array::from_fn(|a| at[a] + q[a])).abs())
                        .fold(0.0, f64::max),
                };
                let total = sum.iter().zip(tissues.mass).map(|(v, m)| v.norm() * m);
                bound.push(depth * total.sum::<f64>());
                out.seen.push(Coherence {
                    readout: r,
                    k: at,
                    tau: s.tau,
                });
                out.past.extend(past);
                out.amp.extend(sum.iter().map(|v| {
                    let v = v * turned;
                    C32::new(v.re as f32, v.im as f32)
                }));
            }
        }
        if i + 1 == p.periods.len() {
            break;
        }
        if period.dt_s != timing {
            timing = period.dt_s;
            for l in 0..w {
                decay[0][l] = (-timing / t2[l]).exp() as f32;
                decay[1][l] = (-timing / t1[l]).exp() as f32;
            }
        }
        let ([x, y, z], shift) = seen_by(period.q);
        let seen = Seen {
            q: [x, y, z, shift],
            m1: seen_by(period.m1).0,
            b: period.b,
            dt: period.dt_s,
            pose: poses.of(period).unwrap_or(0),
        };
        let bounds = Bounds {
            size: &sizes,
            decay: decay.each_ref().map(|d| most(d)),
            adc: least(tissues.adc).max(0.0),
        };
        if written {
            places = places.step(graph, i, w, &mut hops);
        } else {
            let (after, wrong) = places
                .advance(graph, i, &seen, &bounds, reach, w, &mut hops)
                .map_err(|e| Error::Value(format!("{e} or use method='cells'")))?;
            places = after;
            out.merged = out.merged.max(wrong);
        }
        next.clear();
        next.resize(size * places.len(), 0.0);
        carry(&amp, &mut next, &hops, &decay, &adc);
        // The zero state is its own mirror: at 0 both transverse slots hold F_0.
        let (a, rest) = next.split_at_mut(2 * w);
        rest[..2 * w].copy_from_slice(a);
        for (o, e) in rest[2 * w..3 * w].iter_mut().zip(&decay[1]) {
            *o += 1.0 - e;
        }
        std::mem::swap(&mut amp, &mut next);
    }
    let faint = FAINT * bound.iter().fold(0.0f64, |m, v| m.max(*v));
    let mut kept = vec![true; bound.len()];
    let mut first = 0;
    for same in out.seen.chunk_by(|a, b| a.readout == b.readout) {
        let mut order: Vec<usize> = (first..first + same.len()).collect();
        order.sort_by(|&a, &b| bound[a].total_cmp(&bound[b]));
        let mut left = faint;
        for i in order {
            left -= bound[i];
            kept[i] = left < 0.0;
        }
        first += same.len();
    }
    let rows = |of: usize| {
        let kept = &kept;
        move |i: usize| kept[i / of.max(1)]
    };
    let mut at = (0.., 0.., 0..);
    out.seen.retain(|_| at.0.next().is_some_and(rows(1)));
    out.amp.retain(|_| at.1.next().is_some_and(rows(nt)));
    out.past.retain(|_| at.2.next().is_some_and(rows(np)));
    Ok(out)
}
