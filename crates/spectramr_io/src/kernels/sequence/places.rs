//! Where the coherences of a state graph lie when the gradients err or the object moves.
//!
//! The graph is that of the sequence as written. What it holds as one state may have come there by
//! ways that a move or an error set apart, so every state has [`Place`]s: one in most, more where a
//! single one would put an amplitude off by more than [`SPLIT`].

use super::graph::{A, B, Graph, Route, Z, b_value};
use super::lanes::{Hop, LANES};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

/// The amplitude (of the equilibrium) times radians that one place may stand in for another.
const SPLIT: f64 = 2e-6;
/// Diffusion weightings below this (s/mm^2) change no tissue by more than 4e-6.
const MIN_B: f64 = 1e-3;
/// Amplitudes below this are gone.
const GONE: f64 = 1e-12;
/// Places all states of one period may take.
const MAX_PLACES: usize = 1 << 16;
const NONE: u32 = u32::MAX;

/// How far off a coherence may be at most: the largest coordinates of a cell (m), and by how much its
/// off-resonance differs between poses (Hz).
#[derive(Clone, Copy, Debug)]
pub struct Reach {
    pub m: [f64; 3],
    pub hz: f64,
}

/// `[kx, ky, kz, turns]` in the object's frame of the slot that the state's own sign belongs to.
#[derive(Clone, Copy, Debug)]
struct Place {
    k: [f64; 4],
    /// The amplitudes it is the mean of, added.
    size: f64,
    /// The next place of the same state.
    other: u32,
}

/// The places of the states of one period, and with several poses the dephasing time in each.
pub(super) struct Places {
    place: Vec<Place>,
    past: Vec<f64>,
    np: usize,
    /// The first place of every state.
    head: Vec<u32>,
}

/// One period as the object sees it: the moments turned into its frame, its pose and its length.
pub(super) struct Seen {
    pub q: [f64; 4],
    pub m1: [f64; 3],
    pub b: f64,
    pub dt: f64,
    pub pose: usize,
}

/// What bounds the amplitude a hop carries: the largest of every slot of every place, the slowest
/// decays (transverse, stored) and the smallest ADC.
pub(super) struct Bounds<'a> {
    pub size: &'a [[f32; 3]],
    pub decay: [f64; 2],
    pub adc: f64,
}

fn vector(k: [f64; 4]) -> [f64; 3] {
    [k[0], k[1], k[2]]
}

impl Places {
    /// Everything at rest along z; `np` poses, 0 for one.
    pub fn new(np: usize) -> Self {
        Places {
            place: vec![Place {
                k: [0.0; 4],
                size: f64::INFINITY,
                other: NONE,
            }],
            past: vec![0.0; np],
            np,
            head: vec![0],
        }
    }

    pub fn len(&self) -> usize {
        self.place.len()
    }

    /// The places after `period` of the sequence as written, which are the states of `g`.
    pub fn step(g: &Graph, period: usize, w: usize, hops: &mut Vec<Hop>) -> Places {
        let place = |k: &[f64; 4]| Place {
            k: [k[0], k[1], k[2], 0.0],
            size: f64::INFINITY,
            other: NONE,
        };
        let place: Vec<Place> = g.keys[period + 1].iter().map(place).collect();
        hops.clear();
        hops.extend(g.routes[period].iter().map(|r| Hop {
            src: (6 * r.src as usize + 2 * usize::from(r.from)) * w,
            dst: (6 * r.dst as usize + 2 * usize::from(r.to)) * w,
            stored: usize::from(r.from) == Z,
            both: false,
            b: if f64::from(r.b) > MIN_B { r.b } else { 0.0 },
        }));
        let head = (0..place.len() as u32).collect();
        let (past, np) = (vec![], 0);
        Places {
            place,
            past,
            np,
            head,
        }
    }

    /// `(place, slot, k, dephasing per pose)` of the coherence in slot `from` of `state`.
    pub fn of(&self, state: usize, from: usize) -> Vec<(usize, usize, [f64; 4], Vec<f64>)> {
        let mut out = vec![];
        let mut at = self.head.get(state).copied().unwrap_or(NONE);
        while at != NONE {
            let i = at as usize;
            // The two slots of the zero state at 0 are one coherence, elsewhere they are two.
            let slots = if state == 0 && i != 0 {
                A..B + 1
            } else {
                from..from + 1
            };
            for slot in slots {
                let sign = if slot == B { -1.0 } else { 1.0 };
                let past = &self.past[i * self.np..][..self.np];
                let past = past.iter().map(|v| v * sign).collect();
                out.push((i, slot, self.place[i].k.map(|v| v * sign), past));
            }
            at = self.place[i].other;
        }
        out
    }

    /// The radians that lie between `(k, past)` and place `i`.
    fn off(&self, i: usize, k: &[f64; 4], past: &[f64], reach: &Reach) -> f64 {
        let to = &self.place[i].k;
        let d: [f64; 4] = std::array::from_fn(|a| (k[a] - to[a]).abs());
        let there = &self.past[i * self.np..][..self.np];
        let late: f64 = past.iter().zip(there).map(|(a, b)| (a - b).abs()).sum();
        let turns = d[0] * reach.m[0] + d[1] * reach.m[1] + d[2] * reach.m[2] + d[3];
        TAU * (turns + 0.5 * late * reach.hz)
    }

    /// The place among those of `state` for amplitude `size` at `(k, past)`, new if none will do.
    /// Returns it and the amplitude put wrong times by how much.
    fn land(
        &mut self,
        state: usize,
        k: [f64; 4],
        past: &[f64],
        size: f64,
        reach: &Reach,
    ) -> (usize, f64) {
        let (mut best, mut least) = (NONE, f64::INFINITY);
        let mut at = self.head[state];
        while at != NONE {
            let off = self.off(at as usize, &k, past, reach);
            if off < least {
                (best, least) = (at, off);
            }
            at = self.place[at as usize].other;
        }
        let cost = |p: &Place| least.min(2.0) * size.min(p.size);
        if best != NONE {
            let p = &mut self.place[best as usize];
            let wrong = cost(p);
            if wrong <= SPLIT {
                let p = &mut self.place[best as usize];
                p.size += size;
                let share = if p.size.is_finite() {
                    size / p.size
                } else {
                    0.0
                };
                (0..4).for_each(|a| p.k[a] += share * (k[a] - p.k[a]));
                let there = &mut self.past[best as usize * self.np..][..self.np];
                there
                    .iter_mut()
                    .zip(past)
                    .for_each(|(t, v)| *t += share * (v - *t));
                return (best as usize, wrong);
            }
        }
        let n = self.place.len();
        self.place.push(Place {
            k,
            size,
            other: self.head[state],
        });
        // The first place of the zero state stays its head: nothing else lies at 0.
        if state == 0 {
            self.place[n].other = self.place[0].other;
            self.place[0].other = n as u32;
        } else {
            self.head[state] = n as u32;
        }
        self.past.extend_from_slice(past);
        (n, 0.0)
    }

    /// The places after `seen`, the hops that take the amplitudes there (`w` lanes), and the
    /// largest amplitude put wrong times by how much.
    #[allow(clippy::too_many_arguments)]
    pub fn advance(
        &self,
        g: &Graph,
        period: usize,
        seen: &Seen,
        bounds: &Bounds<'_>,
        reach: &Reach,
        w: usize,
        hops: &mut Vec<Hop>,
    ) -> Result<(Places, f64)> {
        debug_assert_eq!(w % LANES, 0);
        let mut next = Places::new(self.np);
        next.head.resize(g.keys[period + 1].len(), NONE);
        let routes = &g.routes[period];
        hops.clear();
        let (mut worst, mut past) = (0.0f64, vec![0.0; self.np]);
        let mut go = |place: usize, r: &Route, from: usize| -> Result<()> {
            let (to, stored) = (usize::from(r.to), from == Z);
            let sign = if from == B { -1.0 } else { 1.0 };
            let mut k = self.place[place].k.map(|v| v * sign);
            let b = match stored {
                true => b_value(vector(k), seen.dt, [0.0; 3], 0.0),
                false => b_value(vector(k), seen.dt, seen.m1, seen.b),
            };
            let size = f64::from(bounds.size[place][from])
                * bounds.decay[usize::from(stored)]
                * (-b * bounds.adc).exp();
            if size.is_nan() {
                return Err(Error::Value("play: a state is not finite".into()));
            }
            if size < GONE {
                return Ok(());
            }
            let flip = if to == B { -1.0 } else { 1.0 };
            let before = &self.past[place * self.np..][..self.np];
            for (o, v) in past.iter_mut().zip(before) {
                *o = flip * sign * v;
            }
            if !stored {
                (0..4).for_each(|a| k[a] += seen.q[a]);
                if self.np > 0 {
                    past[seen.pose] += flip * seen.dt;
                }
            }
            let (at, wrong) = next.land(r.dst as usize, k.map(|v| v * flip), &past, size, reach);
            worst = worst.max(wrong);
            hops.push(Hop {
                src: (6 * place + 2 * from) * w,
                dst: (6 * at + 2 * to) * w,
                stored,
                both: stored && place != 0 && at == 0,
                b: if b > MIN_B { b as f32 } else { 0.0 },
            });
            Ok(())
        };
        // The routes are in the order of their sources.
        let mut first = 0;
        for (state, &head) in self.head.iter().enumerate() {
            let count = routes[first..]
                .iter()
                .take_while(|r| r.src as usize == state)
                .count();
            let mine = &routes[first..first + count];
            first += count;
            let mut at = head;
            while at != NONE {
                for r in mine {
                    let from = usize::from(r.from);
                    go(at as usize, r, from)?;
                    if state == 0 && at != 0 && from == A {
                        go(at as usize, r, B)?;
                    }
                }
                at = self.place[at as usize].other;
            }
        }
        if next.len() > MAX_PLACES {
            return Err(Error::Value(format!(
                "play by tissue: the motion sets {} coherences apart after RF pulse {period}, more \
                 than {MAX_PLACES}; use method='cells' or raise min_amplitude",
                next.len()
            )));
        }
        Ok((next, worst))
    }
}

#[cfg(test)]
mod tests;
