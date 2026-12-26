//! The states of a program, common to every cell: which coherence goes where in each period, and
//! which ones a readout sees. Built once on the host by following reference tissues.

use super::{C64, Grid, Turns};
use crate::core::error::{Error, Result};
use crate::pulseq::{Period, Program};
use std::collections::HashMap;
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
const NR: usize = REFERENCES.len();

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

/// One triple per reference tissue and flip profile.
type Amp = Vec<[C64; 3]>;

#[derive(Clone)]
struct State {
    k: [f64; 3],
    tau: f64,
    amp: Amp,
}

/// The rotation of `(F_K, F_-K, Z_K)` by flip `a` about phase `p`.
fn rotate(v: [C64; 3], a: f64, p: f64) -> [C64; 3] {
    let (s, c) = a.sin_cos();
    let (c2, s2) = (0.5 * (1.0 + c), 0.5 * (1.0 - c));
    let e = C64::from_polar(1.0, p);
    let i = C64::new(0.0, 1.0);
    [
        v[A] * c2 + e * e * v[B].conj() * s2 - i * e * v[Z] * s,
        v[B] * c2 + e * e * v[A].conj() * s2 - i * e * v[Z].conj() * s,
        v[Z] * c - i * 0.5 * s * (e.conj() * v[A] - e * v[B].conj()),
    ]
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

fn largest(a: &Amp, slot: usize) -> f64 {
    a.iter().map(|v| v[slot].norm()).fold(0.0, f64::max)
}

struct Next {
    states: Vec<State>,
    index: HashMap<[i64; 4], usize>,
    unit_k: f64,
    rows: usize,
}

impl Next {
    fn new(unit_k: f64, rows: usize) -> Self {
        let zero = State {
            k: [0.0; 3],
            tau: 0.0,
            amp: vec![[C64::default(); 3]; rows],
        };
        Next {
            states: vec![zero],
            index: HashMap::from([([0; 4], 0)]),
            unit_k,
            rows,
        }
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
        let n = self.states.len();
        let at = *self.index.entry(id).or_insert(n);
        if at == n {
            self.states.push(State {
                k,
                tau,
                amp: vec![[C64::default(); 3]; self.rows],
            });
        }
        (at, slot)
    }
}

fn advance(now: &[State], p: &Period, unit_k: f64, rows: usize) -> (Next, Vec<Route>) {
    let mut next = Next::new(unit_k, rows);
    let mut routes = Vec::with_capacity(3 * now.len());
    for (s, st) in now.iter().enumerate() {
        for from in [A, B, Z] {
            if (s == 0 && from == B) || largest(&st.amp, from) == 0.0 {
                continue;
            }
            let sign = if from == B { -1.0 } else { 1.0 };
            let k = st.k.map(|v| v * sign);
            let (dst, to, b, bt) = if from == Z {
                let (d, to) = next.slot(k, st.tau);
                debug_assert_eq!(to, A);
                let bt = b_tensor(k, p.dt_s, [0.0; 3], [0.0; 6]);
                (d, Z, b_value(k, p.dt_s, [0.0; 3], 0.0), bt)
            } else {
                let q = std::array::from_fn(|a| k[a] + p.q[a]);
                let (d, to) = next.slot(q, st.tau * sign + p.dt_s);
                let bt = b_tensor(k, p.dt_s, p.m1, p.bt);
                (d, to, b_value(k, p.dt_s, p.m1, p.b), bt)
            };
            for (r, amp) in st.amp.iter().enumerate() {
                let [t1, t2, _] = REFERENCES[r % NR];
                let e = (-p.dt_s / if from == Z { t1 } else { t2 }).exp();
                next.states[dst].amp[r][to] += amp[from] * e;
            }
            routes.push(Route {
                src: s as u32,
                from: from as u8,
                dst: dst as u32,
                to: to as u8,
                b: b as f32,
                bt: bt.map(|v| v as f32),
            });
        }
    }
    for (r, amp) in next.states[0].amp.iter_mut().enumerate() {
        amp[Z] += 1.0 - (-p.dt_s / REFERENCES[r % NR][0]).exp();
    }
    (next, routes)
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
    let rows = NR * flips.len().max(1);
    let mut now = Next::new(unit_k, rows).states;
    for a in &mut now[0].amp {
        a[Z] = C64::new(1.0, 0.0);
    }
    for (i, period) in p.periods.iter().enumerate() {
        let key = |s: &State| [s.k[0], s.k[1], s.k[2], s.tau];
        out.keys.push(now.iter().map(key).collect());
        for st in &mut now {
            for (r, a) in st.amp.iter_mut().enumerate() {
                let scale = flips.get(r / NR).map_or(1.0, |f| f[i]);
                let flip = period.flip_deg * scale * REFERENCES[r % NR][2];
                *a = rotate(*a, flip.to_radians(), period.phase_rad);
            }
        }
        for r in &p.readouts[period.readouts.clone()] {
            let mut seen = Vec::new();
            for (s, st) in now.iter().enumerate() {
                for (from, sign) in [(A, 1.0), (B, -1.0)] {
                    if s == 0 && from == B {
                        continue;
                    }
                    let k: [f64; 3] = st.k.map(|v| v * sign);
                    let weight =
                        r.q.iter()
                            .map(|q| turns.response(grid, std::array::from_fn(|a| k[a] + q[a])))
                            .fold(0.0, f64::max);
                    if largest(&st.amp, from) * weight <= min_amplitude.max(1e-12) {
                        continue;
                    }
                    let t = r.t_s[r.t_s.len() / 2];
                    seen.push(Seen {
                        state: s as u32,
                        from: from as u8,
                        k,
                        own: k,
                        tau: st.tau * sign,
                        b: b_value(k, t, r.m1, r.b),
                        bt: b_tensor(k, t, r.m1, r.bt),
                    });
                }
            }
            out.seen.push(seen);
        }
        out.states = out.states.max(now.len());
        let (next, mut routes) = advance(&now, period, unit_k, rows);
        // Drop the weak states and renumber the rest.
        let mut new = vec![u32::MAX; next.states.len()];
        now = Vec::with_capacity(next.states.len());
        for (j, st) in next.states.into_iter().enumerate() {
            let size = [A, B, Z]
                .map(|v| largest(&st.amp, v))
                .into_iter()
                .fold(0.0, f64::max);
            if j == 0 || size > min_amplitude {
                new[j] = now.len() as u32;
                now.push(st);
            } else {
                out.dropped = out.dropped.max(size);
            }
        }
        if now.len() > MAX_STATES {
            return Err(Error::Value(format!(
                "play: {} states are needed after RF pulse {i}, more than {MAX_STATES}; raise min_amplitude",
                now.len()
            )));
        }
        routes.retain(|r| new[r.dst as usize] != u32::MAX);
        for r in &mut routes {
            r.dst = new[r.dst as usize];
        }
        // The zero state is its own mirror: both slots hold F_0.
        for a in &mut now[0].amp {
            a[B] = a[A];
        }
        out.routes.push(routes);
    }
    out.states = out.states.max(now.len());
    let readouts: Vec<_> = p.periods.iter().map(|p| p.readouts.clone()).collect();
    Ok(super::live::pruned(out, &readouts))
}
