//! The states of a program, common to every cell: which coherence goes where in each period, and
//! which ones a readout sees. Built once on the host by following reference tissues.

use super::amps::{Block, Hop, NONE, Turn, carry, rotate, sizes};
use super::{Grid, Turns};
use crate::core::error::{Error, Result};
use crate::core::fxhash::FxMap;
use crate::pulseq::{Period, Program, Readout};
use std::f64::consts::PI;

/// `[T1 s, T2 s, B1 scale]` of the cells that decide which states matter: fluid and brain over
/// the transmit range, without diffusion, so a state is kept when any of them needs it.
pub const REFERENCES: [[f64; 3]; 6] = [
    [4.5, 2.2, 0.7],
    [4.5, 2.2, 1.0],
    [4.5, 2.2, 1.3],
    [0.5, 0.1, 0.7],
    [0.5, 0.1, 1.0],
    [0.5, 0.1, 1.3],
];
pub(super) const NR: usize = REFERENCES.len();

/// States one period may hold.
const MAX_STATES: usize = 4096;

/// Which member of a state triple `(F_K, F_-K, Z_K)`.
pub(super) const A: usize = 0;
pub(super) const B: usize = 1;
pub(super) const Z: usize = 2;

/// Where one coherence goes over a period, and its diffusion weighting (s/mm^2).
#[derive(Clone, Copy, Debug)]
pub struct Route {
    pub src: u32,
    pub from: u8,
    pub dst: u32,
    pub to: u8,
    pub b: f32,
    /// The tensor of `b` as in `Period::bt`.
    pub bt: [f32; 6],
}

/// A coherence a readout sees: `k` and `tau` at the period's start, `k` as written and `own` as the
/// object gathered it, in its own frame; a cell's response is that at `own`.
#[derive(Clone, Copy, Debug)]
pub struct Seen {
    pub state: u32,
    pub from: u8,
    pub k: [f64; 3],
    pub own: [f64; 3],
    pub tau: f64,
    pub b: f64,
    pub bt: [f64; 6],
}

#[derive(Clone, Debug, Default)]
pub struct Graph {
    /// Per period: the routes to the states of the next one.
    pub routes: Vec<Vec<Route>>,
    /// Per period: `[kx, ky, kz, tau]` of its states, which a change of pose needs.
    pub keys: Vec<Vec<[f64; 4]>>,
    /// Per readout.
    pub seen: Vec<Vec<Seen>>,
    /// Largest state count of any period, and of the states that lead to a readout, which are kept.
    pub states: usize,
    pub held: usize,
    /// Largest reference amplitude that was dropped anywhere, and of a turning object the largest
    /// that one way through the poses put wrong by standing in for another.
    pub dropped: f64,
    pub merged: f64,
}

/// `4 pi^2 int |K + q|^2 dt` in s/mm^2 from the moments of `q`.
pub(super) fn b_value(k: [f64; 3], dt: f64, m1: [f64; 3], b: f64) -> f64 {
    let k2: f64 = k.iter().map(|v| v * v).sum();
    let c: f64 = k.iter().zip(m1).map(|(a, b)| a * b).sum();
    (b + 4e-6 * PI * PI * (k2 * dt + 2.0 * c)).max(0.0)
}

/// [`b_value`] as a tensor, `[xx, yy, zz, xy, xz, yz]`, which a nonlinear gradient needs.
pub(super) fn b_tensor(k: [f64; 3], dt: f64, m1: [f64; 3], bt: [f64; 6]) -> [f64; 6] {
    let pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)];
    std::array::from_fn(|i| {
        let (a, c) = pairs[i];
        bt[i] + 4e-6 * PI * PI * (k[a] * k[c] * dt + k[a] * m1[c] + k[c] * m1[a])
    })
}

/// Moments closer than this (cycles/m) are one coherence: 0.0005 cycles over half a metre.
pub const SAME_K: f64 = 1e-3;

/// Integer key of a state; `-K` maps to the negated key.
fn key(k: [f64; 3], tau: f64, unit_k: f64) -> [i64; 4] {
    let r = |v: f64, unit: f64| (v / unit).round() as i64;
    [
        r(k[0], unit_k),
        r(k[1], unit_k),
        r(k[2], unit_k),
        r(tau, 1e-9),
    ]
}

/// The states of the next period.
struct Next {
    /// `[kx, ky, kz, tau]`.
    keys: Vec<[f64; 4]>,
    index: FxMap<[i64; 4], usize>,
    unit_k: f64,
}

impl Next {
    /// Holds the state at 0 alone.
    fn clear(&mut self) {
        self.keys.clear();
        self.keys.push([0.0; 4]);
        self.index.clear();
        self.index.insert([0; 4], 0);
    }

    /// The state and slot that hold the coherence at `(k, tau)`.
    fn slot(&mut self, k: [f64; 3], tau: f64) -> (usize, usize) {
        let id = key(k, tau, self.unit_k);
        let positive = id.iter().find(|v| **v != 0).is_none_or(|v| *v > 0);
        let (id, k, tau, slot) = if positive {
            (id, k, tau, A)
        } else {
            (id.map(|v| -v), k.map(|v| -v), -tau, B)
        };
        let n = self.keys.len();
        let at = *self.index.entry(id).or_insert(n);
        if at == n {
            self.keys.push([k[0], k[1], k[2], tau]);
        }
        (at, slot)
    }

    /// The states that `now` turns into over `p`, and the way there of every coherence that is not 0.
    fn advance(&mut self, now: &[[f64; 4]], size: &[[f64; 3]], p: &Period, hops: &mut Vec<Hop>) {
        self.clear();
        hops.clear();
        for (src, (at, size)) in now.iter().zip(size).enumerate() {
            for from in [A, B, Z] {
                if (src == 0 && from == B) || size[from] == 0.0 || (p.spoiled && from != Z) {
                    continue;
                }
                let (k, tau) = signed(at, from);
                let (dst, to) = if from == Z {
                    let (dst, to) = self.slot(k, tau);
                    debug_assert_eq!(to, A);
                    (dst, Z)
                } else {
                    self.slot(std::array::from_fn(|a| k[a] + p.q[a]), tau + p.dt_s)
                };
                hops.push(Hop { src, from, dst, to });
            }
        }
    }
}

/// `k` and `tau` of the coherence `slot` of the state at `key`.
fn signed(key: &[f64; 4], slot: usize) -> ([f64; 3], f64) {
    let [x, y, z, tau] = if slot == B { key.map(|v| -v) } else { *key };
    ([x, y, z], tau)
}

/// The diffusion weighting of what `hop` carries over `p`, to the state `dst` of those that stay.
fn route(hop: &Hop, dst: u32, now: &[[f64; 4]], p: &Period) -> Route {
    let (k, _) = signed(&now[hop.src], hop.from);
    let (m1, b, bt) = match hop.from {
        Z => ([0.0; 3], 0.0, [0.0; 6]),
        _ => (p.m1, p.b, p.bt),
    };
    Route {
        src: hop.src as u32,
        from: hop.from as u8,
        dst,
        to: hop.to as u8,
        b: b_value(k, p.dt_s, m1, b) as f32,
        bt: b_tensor(k, p.dt_s, m1, bt).map(|v| v as f32),
    }
}

/// The coherences of the states `keys` whose amplitude (`size`) times a cell's response is above
/// `floor` at some sample of `r`.
fn seen(
    r: &Readout,
    grid: &Grid,
    turns: Turns,
    keys: &[[f64; 4]],
    size: &[[f64; 3]],
    floor: f64,
) -> Vec<Seen> {
    // A response is largest in the middle of the plane, so where kz stays that may settle a run.
    let runs: Vec<&[[f64; 3]]> = r.q.chunk_by(|a, b| a[2] == b[2]).collect();
    let mut out = Vec::new();
    for (s, (key, size)) in keys.iter().zip(size).enumerate() {
        for from in [A, B] {
            // No response is above 1.
            if (s == 0 && from == B) || size[from] <= floor {
                continue;
            }
            let (k, tau) = signed(key, from);
            let above = |q: [f64; 3]| {
                let at = std::array::from_fn(|a| k[a] + q[a]);
                size[from] * turns.response(grid, at) > floor
            };
            if !runs
                .iter()
                .any(|run| above([-k[0], -k[1], run[0][2]]) && run.iter().any(|q| above(*q)))
            {
                continue;
            }
            let t = r.t_s[r.t_s.len() / 2];
            out.push(Seen {
                state: s as u32,
                from: from as u8,
                k,
                own: k,
                tau,
                b: b_value(k, t, r.m1, r.b),
                bt: b_tensor(k, t, r.m1, r.bt),
            });
        }
    }
    out
}

pub fn graph(p: &Program, grid: &Grid, min_amplitude: f64) -> Result<Graph> {
    graph_merging(p, grid, min_amplitude, SAME_K)
}

/// [`graph`] with coherences whose moments differ by less than `unit_k` cycles/m held as one.
/// Eddy currents leave each repetition a slightly different moment, and the states multiply.
pub fn graph_merging(p: &Program, grid: &Grid, min_amplitude: f64, unit_k: f64) -> Result<Graph> {
    graph_layers(p, grid, min_amplitude, unit_k, &[], Turns::None)
}

/// [`graph_merging`] for layers that share the program but not its flip angles: `flips` holds one
/// factor per period for every layer (empty for the program's own), and a state any layer needs
/// is kept. With `turns` a readout sees every coherence that some history of the object may bring
/// into its cells' response; [`super::turned`] and [`super::tabulate`] tell which do.
pub fn graph_layers(
    p: &Program,
    grid: &Grid,
    min_amplitude: f64,
    unit_k: f64,
    flips: &[Vec<f64>],
    turns: Turns,
) -> Result<Graph> {
    if !(SAME_K..=1.0).contains(&unit_k) {
        return Err(Error::Value(format!(
            "play: the merging moment must be in [{SAME_K}, 1] cycles/m, got {unit_k}"
        )));
    }
    if !(0.0..=0.1).contains(&min_amplitude) {
        return Err(Error::Value(format!(
            "play: min_amplitude must be in [0, 0.1], got {min_amplitude}"
        )));
    }
    let mut out = Graph::default();
    let floor = min_amplitude.max(1e-12);
    // Blocks per state: one for every layer.
    let n = flips.len().max(1);
    let mut next = Next {
        keys: Vec::new(),
        index: FxMap::default(),
        unit_k,
    };
    let mut now = vec![[0.0; 4]];
    let mut amp = vec![NONE; n];
    amp.iter_mut().for_each(|b| b[2 * Z] = [1.0; NR]);
    let (mut after, mut hops, mut size) = (Vec::<Block>::new(), Vec::new(), Vec::new());
    for (i, period) in p.periods.iter().enumerate() {
        let turned: Vec<Turn> = (0..n)
            .map(|l| Turn::new(period.flip_deg * flips.get(l).map_or(1.0, |f| f[i])))
            .collect();
        rotate(&mut amp, &turned, period.phase_rad);
        sizes(&amp, n, &mut size);
        for r in &p.readouts[period.readouts.clone()] {
            out.seen.push(seen(r, grid, turns, &now, &size, floor));
        }
        out.states = out.states.max(now.len());
        next.advance(&now, &size, period, &mut hops);
        after.clear();
        after.resize(next.keys.len() * n, NONE);
        let decay = [0, 1].map(|t| REFERENCES.map(|row| (-period.dt_s / row[t]).exp()));
        carry(&amp, &mut after, &hops, &decay, n);
        for block in &mut after[..n] {
            for (z, e) in block[2 * Z].iter_mut().zip(&decay[0]) {
                *z += 1.0 - e;
            }
        }
        // Drop the weak states and renumber the rest.
        sizes(&after, n, &mut size);
        let mut new = vec![u32::MAX; next.keys.len()];
        let mut kept = Vec::with_capacity(next.keys.len());
        for (j, size) in size.iter().enumerate() {
            let size = size.iter().fold(0.0, |m, v| f64::max(m, *v));
            if j == 0 || size > min_amplitude {
                new[j] = kept.len() as u32;
                after.copy_within(j * n..(j + 1) * n, kept.len() * n);
                kept.push(next.keys[j]);
            } else {
                out.dropped = out.dropped.max(size);
            }
        }
        after.truncate(kept.len() * n);
        if kept.len() > MAX_STATES {
            return Err(Error::Value(format!(
                "play: {} states are needed after RF pulse {i}, more than {MAX_STATES}; raise min_amplitude, or read the file with ideal_spoiling",
                kept.len()
            )));
        }
        let stays = hops.iter().filter(|h| new[h.dst] != u32::MAX);
        let routes = stays.map(|h| route(h, new[h.dst], &now, period)).collect();
        out.routes.push(routes);
        // The zero state is its own mirror: both slots hold F_0.
        for b in &mut after[..n] {
            (b[2 * B], b[2 * B + 1]) = (b[2 * A], b[2 * A + 1]);
        }
        out.keys.push(std::mem::replace(&mut now, kept));
        std::mem::swap(&mut amp, &mut after);
    }
    out.states = out.states.max(now.len());
    let readouts: Vec<_> = p.periods.iter().map(|p| p.readouts.clone()).collect();
    Ok(super::live::pruned(out, &readouts))
}

#[cfg(test)]
mod tests;
