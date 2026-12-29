//! The state amplitudes of a block of cells, carried through every period.

use super::field::concomitant_hz;
use super::graph::{A, B, Graph, Z};
use super::{C32, C64, Grid, Object, Poses, Spins, occupied};
use crate::core::error::Result;
use crate::pulseq::{Period, Program};
use std::f64::consts::TAU;

/// Diffusion weightings below this (s/mm^2) change no tissue by more than 4e-6.
const MIN_B: f64 = 1e-3;

/// The occupied cells of some rows.
pub(super) struct Block<'a> {
    /// Cell indices, and the `(row, range)` runs of `cell`.
    pub cell: Vec<usize>,
    pub rows: Vec<(usize, std::ops::Range<usize>)>,
    /// Scanner positions of the cells in the current pose.
    pub r: Vec<[f64; 3]>,
    /// Their positions on the object grid.
    home: Vec<[f64; 3]>,
    pub poses: &'a Poses,
    warp: Option<&'a [f32]>,
    pub pose: usize,
    b0: &'a [f32],
    b1_scale: &'a [f32],
    cells: usize,
    pub t2: Vec<f64>,
    /// `1 / T2'`, 0 for none.
    pub r2_prime: Vec<f64>,
    pub pd: Vec<f32>,
    /// Intravoxel spread of the off-resonance, Hz along x, y, z; empty for none.
    pub spread: Vec<[f64; 3]>,
    pub adc: Vec<f64>,
    pub f_hz: Vec<f64>,
    t1: Vec<f64>,
    b1: Vec<f64>,
    /// `(state, slot, cell)`.
    pub amp: Vec<C32>,
}

impl<'a> Block<'a> {
    pub fn new(
        grid: &Grid,
        poses: &'a Poses,
        o: &Object<'a>,
        t2_prime_ms: Option<&[f32]>,
        warp: Option<&'a [f32]>,
        rows: std::ops::Range<usize>,
    ) -> Result<Self> {
        let w = grid.cells.1;
        let cell = occupied(o, w, rows.clone())?;
        let get = |m: &[f32], unit: f64| cell.iter().map(|&i| f64::from(m[i]) * unit).collect();
        let runs = rows
            .map(|y| {
                let at = |i: usize| cell.partition_point(|&c| c < i);
                (y, at(y * w)..at((y + 1) * w))
            })
            .filter(|(_, r)| !r.is_empty())
            .collect();
        let home: Vec<[f64; 3]> = cell.iter().map(|&i| grid.position(i / w, i % w)).collect();
        Ok(Block {
            rows: runs,
            r: home.clone(),
            home,
            poses,
            warp,
            pose: 0,
            b0: o.b0_hz,
            b1_scale: o.b1,
            cells: grid.cells.0 * grid.cells.1,
            t1: get(o.t1_ms, 1e-3),
            t2: get(o.t2_ms, 1e-3),
            r2_prime: match t2_prime_ms {
                Some(m) => cell.iter().map(|&i| 1e3 / f64::from(m[i])).collect(),
                None => vec![0.0; cell.len()],
            },
            pd: cell.iter().map(|&i| o.pd[i]).collect(),
            spread: o.spread.map_or_else(Vec::new, |m| {
                let n = grid.cells.0 * grid.cells.1;
                cell.iter()
                    .map(|&i| std::array::from_fn(|a| f64::from(m[a * n + i])))
                    .collect()
            }),
            adc: get(o.adc, 1.0),
            f_hz: cell
                .iter()
                .map(|&i| {
                    f64::from(o.b0_hz[i])
                        + f64::from(o.ppm[i]) * crate::kernels::GAMMA_MHZ_T * grid.field_t
                })
                .collect(),
            b1: get(o.b1, 1.0),
            amp: Vec::new(),
            cell,
        })
    }

    pub fn is_empty(&self) -> bool {
        self.cell.is_empty()
    }

    /// The warp's entry `row` of cell `j` in `pose`, 0 rows first.
    fn warp_at(&self, pose: usize, row: usize, j: usize) -> Option<f64> {
        let at = (9 * pose + row) * self.cells + self.cell[j];
        self.warp.map(|w| f64::from(w[at]))
    }

    /// How far from its position a nonlinear gradient encodes cell `j` in `pose`, metres.
    pub fn displaced(&self, pose: usize, j: usize) -> Option<[f64; 3]> {
        self.warp?;
        Some(std::array::from_fn(|a| {
            self.warp_at(pose, a, j).unwrap_or(0.0)
        }))
    }

    /// The diffusion weighting cell `j` sees of a coherence with trace `b` and tensor `bt`.
    pub fn weighting(&self, j: usize, b: f64, bt: &[f64; 6]) -> f64 {
        match self.warp {
            None => b,
            Some(_) => (0..6)
                .filter_map(|i| Some(self.warp_at(self.pose, 3 + i, j)? * bt[i]))
                .sum::<f64>()
                .max(0.0),
        }
    }

    /// Moves the cells to `pose`, with `ppm` already in `f_hz`. The phase a coherence has gathered
    /// stays with its spins: `F e^(-2 pi i (K.r + f tau))` is the same before and after.
    fn set_pose(&mut self, pose: usize, keys: &[[f64; 4]]) {
        let n = self.cell.len();
        let (old, new) = (self.pose * self.cells, pose * self.cells);
        let at = &self.poses.poses[pose];
        let r: Vec<[f64; 3]> = self.home.iter().map(|&r| at.apply(r)).collect();
        let df: Vec<f64> = self
            .cell
            .iter()
            .map(|&i| f64::from(self.b0[new + i]) - f64::from(self.b0[old + i]))
            .collect();
        // The shift of each cell's encoded position.
        let shift: Vec<[f64; 3]> = (0..n)
            .map(|j| {
                let was = self.displaced(self.pose, j).unwrap_or([0.0; 3]);
                let is = self.displaced(pose, j).unwrap_or([0.0; 3]);
                std::array::from_fn(|d| (self.r[j][d] + was[d]) - (r[j][d] + is[d]))
            })
            .collect();
        for (state, key) in self.amp.chunks_mut(3 * n).zip(keys) {
            let (a, rest) = state.split_at_mut(n);
            let (b, z) = rest.split_at_mut(n);
            for (j, ((a, b), z)) in a.iter_mut().zip(b).zip(z).enumerate() {
                let moved: f64 = (0..3).map(|d| key[d] * shift[j][d]).sum();
                let turns = moved - key[3] * df[j];
                let (s, c) = (-TAU * turns.fract()).sin_cos();
                let e = C32::new(c as f32, s as f32);
                *a *= e;
                *b *= e.conj();
                *z *= e;
            }
        }
        for (f, d) in self.f_hz.iter_mut().zip(&df) {
            *f += d;
        }
        for (b1, &i) in self.b1.iter_mut().zip(&self.cell) {
            *b1 = f64::from(self.b1_scale[new + i]);
        }
        self.r = r;
        self.pose = pose;
    }

    fn rotate(&mut self, p: &Period, states: usize) {
        let n = self.cell.len();
        let coefficient: Vec<[f32; 3]> = self
            .b1
            .iter()
            .map(|b| {
                let (s, c) = (p.flip_deg * b).to_radians().sin_cos();
                [(0.5 * (1.0 + c)) as f32, (0.5 * (1.0 - c)) as f32, s as f32]
            })
            .collect();
        let e = C64::from_polar(1.0, p.phase_rad);
        let ie = e * C64::new(0.0, 1.0);
        let (ee, ie) = (e * e, C32::new(ie.re as f32, ie.im as f32));
        let ee = C32::new(ee.re as f32, ee.im as f32);
        for s in self.amp.chunks_mut(3 * n).take(states) {
            let (a, rest) = s.split_at_mut(n);
            let (b, z) = rest.split_at_mut(n);
            for (((a, b), z), &[c2, s2, sin]) in a.iter_mut().zip(b).zip(z).zip(&coefficient) {
                let (fa, fb, fz) = (*a, *b, *z);
                *a = fa * c2 + ee * fb.conj() * s2 - ie * fz * sin;
                *b = fb * c2 + ee * fa.conj() * s2 - ie * fz.conj() * sin;
                *z = fz * (c2 - s2) + (ie.conj() * fa + ie * fb.conj()) * (0.5 * sin);
            }
        }
    }

    /// Cycles of concomitant phase of every cell over `nodes`, added to `out`.
    fn concomitant(&self, grid: &Grid, nodes: &[[f64; 4]], out: &mut [f64]) {
        let Some(axis) = grid.concomitant else {
            return;
        };
        for n in nodes.iter().filter(|n| n[0] > 0.0) {
            for (o, r) in out.iter_mut().zip(&self.r) {
                *o += n[0] * concomitant_hz([n[1], n[2], n[3]], *r, grid.field_t, axis);
            }
        }
    }

    /// Plays the program; `see(block, readout, cycles)` gets the amplitudes just after the RF
    /// pulse of the readout's period and the concomitant phase at each of its segment centres.
    pub fn run(
        &mut self,
        p: &Program,
        g: &Graph,
        grid: &Grid,
        spins: Option<&Spins<'_>>,
        mut see: impl FnMut(&Block, usize, &[Vec<f64>]),
    ) {
        let n = self.cell.len();
        let zero = C32::new(0.0, 0.0);
        self.amp = vec![zero; 3 * n * g.held];
        let mut next = self.amp.clone();
        self.amp[Z * n..3 * n].fill(C32::new(1.0, 0.0));
        let mut states = 1;
        if let Some(first) = p.periods.first().and_then(|p| self.poses.of(p)) {
            // Nothing is coherent yet, so the object is placed without a phase.
            self.set_pose(first, &[]);
        }
        let mut decay = vec![[0f32; 2]; n];
        let mut timing = f64::NAN;
        for (index, ((period, routes), keys)) in
            p.periods.iter().zip(&g.routes).zip(&g.keys).enumerate()
        {
            if let Some(pose) = self.poses.of(period)
                && pose != self.pose
            {
                self.set_pose(pose, keys);
            }
            match spins {
                None => self.rotate(period, states),
                Some(s) => s.rotate(index, period, &self.cell, &mut self.amp, states),
            }
            let mut cycles = vec![0f64; n];
            let mut done = 0;
            for i in period.readouts.clone() {
                let at: Vec<Vec<f64>> = p.readouts[i]
                    .segments
                    .iter()
                    .map(|s| {
                        self.concomitant(grid, &period.nodes[done..s.nodes], &mut cycles);
                        done = s.nodes;
                        cycles.clone()
                    })
                    .collect();
                see(self, i, &at);
            }
            self.concomitant(grid, &period.nodes[done..], &mut cycles);
            if period.dt_s != timing {
                timing = period.dt_s;
                for (d, (t1, t2)) in decay.iter_mut().zip(self.t1.iter().zip(&self.t2)) {
                    *d = [(-timing / t1).exp() as f32, (-timing / t2).exp() as f32];
                }
            }
            let turn: Vec<C32> = cycles
                .iter()
                .zip(&decay)
                .map(|(c, d)| {
                    let (s, c) = (-TAU * c).sin_cos();
                    C32::new(c as f32 * d[1], s as f32 * d[1])
                })
                .collect();
            states = routes.iter().map(|r| r.dst as usize + 1).max().unwrap_or(1);
            next[..3 * n * states].fill(zero);
            for r in routes {
                let src = &self.amp[(3 * r.src as usize + r.from as usize) * n..][..n];
                let dst = &mut next[(3 * r.dst as usize + r.to as usize) * n..][..n];
                let (b, bt) = (f64::from(r.b), r.bt.map(f64::from));
                let weighted: Vec<f32> = match b > MIN_B {
                    true => (0..n)
                        .map(|i| (-self.weighting(i, b, &bt) * self.adc[i]).exp() as f32)
                        .collect(),
                    false => Vec::new(),
                };
                let weigh = |i: usize| weighted[i];
                match (r.from as usize == Z, b > MIN_B) {
                    (true, false) => {
                        for ((o, v), d) in dst.iter_mut().zip(src).zip(&decay) {
                            *o += v * d[0];
                        }
                    }
                    (true, true) => {
                        for (i, ((o, v), d)) in dst.iter_mut().zip(src).zip(&decay).enumerate() {
                            *o += v * (d[0] * weigh(i));
                        }
                    }
                    (false, false) => {
                        for ((o, v), t) in dst.iter_mut().zip(src).zip(&turn) {
                            *o += v * t;
                        }
                    }
                    (false, true) => {
                        for (i, ((o, v), t)) in dst.iter_mut().zip(src).zip(&turn).enumerate() {
                            *o += v * t * weigh(i);
                        }
                    }
                }
            }
            for (o, d) in next[Z * n..3 * n].iter_mut().zip(&decay) {
                o.re += 1.0 - d[0];
            }
            // The zero state is its own mirror: both slots hold F_0.
            let (a, b) = next[..2 * n].split_at_mut(n);
            b.copy_from_slice(a);
            debug_assert_eq!((A, B), (0, 1));
            std::mem::swap(&mut self.amp, &mut next);
        }
    }
}
