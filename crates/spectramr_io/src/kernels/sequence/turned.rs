//! The state graph of an object that turns between the pulses.
//!
//! Cells are fixed to the object, so what a cell returns of a coherence depends on the moment as the
//! object gathered it, every part turned by the pose it was played in. Ways that end at one moment as
//! written may differ in it. This splits each state of the graph as written by that moment
//! ([`super::places`]), as finely as the response needs. The phase of a cell is not at stake: the
//! amplitudes of a cell hold it in full, so ways that stay together stay exact at its centre.

use super::graph::{B, Graph, REFERENCES, Route, Seen, Z, b_tensor, b_value};
use super::lanes::{LANES, carry, rotate};
use super::places::Places;
use super::reach::{Bounds, Reach, Rule, Seen as Step};
use super::{Grid, Poses};
use crate::core::error::Result;
use crate::pulseq::Program;
use std::f64::consts::{PI, TAU};

/// One way stands in for another while that puts the amplitude times a cell's response off by no more
/// than half of `min_amplitude`, the most a state left out may hold; this is the least of it.
const LEAST: f64 = 1e-6;
/// The largest slope of `sinc`.
const SLOPE: f64 = 1.371;

/// `g`, the graph as written, of an object in `poses`. `flips` as in [`super::graph_layers`].
pub fn turned(
    p: &Program,
    g: &Graph,
    grid: &Grid,
    poses: &Poses,
    min_amplitude: f64,
    flips: &[Vec<f64>],
) -> Result<Graph> {
    poses.check(p)?;
    let nr = REFERENCES.len();
    let used = nr * flips.len().max(1);
    let w = used.next_multiple_of(LANES);
    let of = |i: usize| -> Vec<f64> {
        (0..w)
            .map(|l| REFERENCES[l.min(used - 1) % nr][i])
            .collect()
    };
    let (t1, t2, b1, adc) = (of(0), of(1), of(2), vec![0f32; w]);
    // In plane the response changes at the edge of the band alone. A step of the image's k-space is a
    // whole change there, as which of its samples lie beyond the edge is a matter of chance, of what an
    // object holds there: for a rectangle over the whole grid 2 / (pi cells) of its sum.
    let edge = |fov_mm: f64, cells: usize| fov_mm * 1e-3 * 2.0 / (PI * cells as f64) / TAU;
    let reach = Reach {
        m: [
            edge(grid.fov_mm.1, grid.cells.1),
            edge(grid.fov_mm.0, grid.cells.0),
            SLOPE * grid.slice_mm * 1e-3 / TAU,
        ],
        hz: 0.0,
    };
    let rule = Rule {
        split: (0.5 * min_amplitude).max(LEAST),
        rest_apart: true,
    };
    let mut places = Places::new(0, rule);
    let mut amp = vec![0f32; 6 * w];
    amp[4 * w..5 * w].fill(1.0);
    let (mut next, mut hops, mut sizes) = (vec![], vec![], vec![]);
    let mut turn: [Vec<f32>; 3] = std::array::from_fn(|_| vec![0f32; w]);
    let mut out = Graph {
        dropped: g.dropped,
        ..Graph::default()
    };
    let most = |v: &[f32]| f64::from(v.iter().fold(0f32, |m, v| m.max(*v)));
    for (i, period) in p.periods.iter().enumerate() {
        let pose = poses.of(period).and_then(|n| poses.current(n));
        let seen_by = |q: [f64; 3]| pose.map_or(q, |p| p.turned(q));
        let back = |k: [f64; 3]| pose.map_or(k, |p| p.unturned(k));
        out.keys.push(places.keys(&g.keys[i]));
        for l in 0..w {
            let factor = flips.get(l / nr).map_or(1.0, |f| f[i]);
            let (s, c) = (period.flip_deg * factor * b1[l]).to_radians().sin_cos();
            turn[0][l] = (0.5 * (1.0 + c)) as f32;
            turn[1][l] = (0.5 * (1.0 - c)) as f32;
            turn[2][l] = s as f32;
        }
        rotate(&mut amp, &turn, period.phase_rad, &mut sizes);
        for r in period.readouts.clone() {
            let read = &p.readouts[r];
            let (q, m1) = (read.q.iter().map(|&q| seen_by(q)), seen_by(read.m1));
            let q: Vec<[f64; 3]> = q.collect();
            let mid = read.t_s[read.t_s.len() / 2];
            let mut seen = vec![];
            for s in &g.seen[r] {
                for (place, slot, at, _) in places.of(s.state as usize, usize::from(s.from)) {
                    let own = [at[0], at[1], at[2]];
                    let weight = q
                        .iter()
                        .map(|q| grid.response(std::array::from_fn(|a| own[a] + q[a])).abs())
                        .fold(0.0, f64::max);
                    let size = f64::from(sizes[place][slot]) * weight;
                    if size <= min_amplitude.max(1e-12) {
                        out.dropped = out.dropped.max(size);
                        continue;
                    }
                    seen.push(Seen {
                        state: place as u32,
                        from: slot as u8,
                        own,
                        b: b_value(own, mid, m1, read.b),
                        bt: b_tensor(back(own), mid, read.m1, read.bt),
                        ..*s
                    });
                }
            }
            out.seen.push(seen);
        }
        out.states = out.states.max(places.len());
        if i + 1 == p.periods.len() {
            out.routes.push(vec![]);
            break;
        }
        let decay = [&t2, &t1]
            .map(|t| -> Vec<f32> { t.iter().map(|t| (-period.dt_s / t).exp() as f32).collect() });
        let [x, y, z] = seen_by(period.q);
        let step = Step {
            q: [x, y, z, 0.0],
            m1: seen_by(period.m1),
            b: period.b,
            dt: period.dt_s,
            pose: 0,
        };
        let bounds = Bounds {
            size: &sizes,
            decay: decay.each_ref().map(|d| most(d)),
            adc: 0.0,
        };
        let (after, wrong) = places.advance(g, i, &step, &bounds, &reach, w, &mut hops)?;
        out.merged = out.merged.max(wrong);
        next.clear();
        next.resize(6 * w * after.len(), 0.0);
        carry(&amp, &mut next, &hops, &decay, &adc);
        let (a, rest) = next.split_at_mut(2 * w);
        rest[..2 * w].copy_from_slice(a);
        for (o, e) in rest[2 * w..3 * w].iter_mut().zip(&decay[1]) {
            *o += 1.0 - e;
        }
        std::mem::swap(&mut amp, &mut next);
        let route = |h: &super::lanes::Hop| {
            let split = |row: usize| (row / (6 * w), row % (6 * w) / (2 * w));
            let ((src, from), (dst, to)) = (split(h.src), split(h.dst));
            let sign = if from == B { -1.0 } else { 1.0 };
            let k = places.moment(src).map(|v| v * sign);
            debug_assert!(!h.both && (from == Z) == h.stored);
            let (m1, bt) = match h.stored {
                true => ([0.0; 3], [0.0; 6]),
                false => (period.m1, period.bt),
            };
            Route {
                src: src as u32,
                from: from as u8,
                dst: dst as u32,
                to: to as u8,
                b: h.b,
                bt: b_tensor(back(k), period.dt_s, m1, bt).map(|v| v as f32),
            }
        };
        out.routes.push(hops.iter().map(route).collect());
        places = after;
    }
    let readouts: Vec<_> = p.periods.iter().map(|p| p.readouts.clone()).collect();
    Ok(super::live::pruned(out, &readouts))
}

#[cfg(test)]
mod tests;
