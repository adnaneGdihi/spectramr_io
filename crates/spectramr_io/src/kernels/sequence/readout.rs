//! The samples of one readout from a block of cells: per coherence, the time course of each cell
//! times the x phase, summed along the row, then the y phase of the row.
//! `readout_lanes` runs the cells side by side; every operation is the one a lone cell would see, in
//! the same order, so a sum has the bits of `readout_by_cell`, which defines it.

use super::field::concomitant_hz;
use super::graph::Graph;
use super::propagate::Block;
use super::readout_lanes::{Course, LANES, Split, Turn, course, gather};
use super::{C32, C64, Grid, dephased};
use crate::pulseq::{Program, Readout};
use std::f64::consts::TAU;

/// The phasor `exp(-2 pi i turns)`.
fn phasor(turns: f64) -> C32 {
    let (s, c) = (-TAU * turns.fract()).sin_cos();
    C32::new(c as f32, s as f32)
}

/// Phases along x, `(x, sample)`, of the last few courses of `k_x`: the lines of a Cartesian scan
/// share one.
#[derive(Default)]
pub(super) struct PhasesX {
    kept: Vec<(Vec<f64>, Split)>,
    next: usize,
}

impl PhasesX {
    const HELD: usize = 4;

    fn of(&mut self, grid: &Grid, k: &[[f64; 3]]) -> &Split {
        let same = |key: &[f64]| {
            key.len() == k.len()
                && key
                    .iter()
                    .zip(k)
                    .all(|(a, k)| a.to_bits() == k[0].to_bits())
        };
        let at = self.kept.iter().position(|(key, _)| same(key));
        let at = at.unwrap_or_else(|| {
            let (w, ns) = (grid.cells.1, k.len().next_multiple_of(LANES));
            let mut out = Split::zeros(w * ns);
            for x in 0..w {
                let u = grid.position(0, x)[0];
                for (m, k) in k.iter().enumerate() {
                    out.set(x * ns + m, phasor(k[0] * u));
                }
            }
            let made = (k.iter().map(|k| k[0]).collect(), out);
            if self.kept.len() < Self::HELD {
                self.kept.push(made);
                return self.kept.len() - 1;
            }
            self.next = (self.next + 1) % Self::HELD;
            self.kept[self.next] = made;
            self.next
        });
        &self.kept[at].1
    }
}

/// What a dwell time does to every cell of one block: `[before, after]` the echo. Kept while neither
/// the pose nor a concomitant field changes the frequencies.
#[derive(Default)]
pub(super) struct Steps {
    dwell_s: f64,
    of: Vec<[C64; 2]>,
}

/// The change of cell `j` over one dwell time at `f` Hz: `[before, after]` the echo.
fn step(block: &Block, j: usize, f: f64, dt: f64) -> [C64; 2] {
    [-1.0, 1.0].map(|sign| {
        let decay = (-dt / block.t2[j] - sign * dt * block.r2_prime[j]).exp();
        C64::from_polar(decay, -TAU * f * dt)
    })
}

impl Steps {
    fn keep(&mut self, block: &Block, grid: &Grid, dt: f64) -> bool {
        if block.poses.count() > 1 || grid.concomitant.is_some() {
            return false;
        }
        if self.of.is_empty() || self.dwell_s.to_bits() != dt.to_bits() {
            let all = 0..block.cell.len();
            self.of = all.map(|j| step(block, j, block.f_hz[j], dt)).collect();
            self.dwell_s = dt;
        }
        true
    }
}

/// How the samples of the coherence at `tau` are turned: by the step before or after its echo, or
/// between two samples, where the share of a cell depends on its T2'.
fn turns(r: &Readout, tau: f64, out: &mut Vec<Turn>) {
    let dt = r.dwell_s;
    out.clear();
    out.extend(r.t_s.iter().map(|t| {
        let tau = tau + t;
        if tau >= 0.0 {
            Turn::After
        } else if tau + dt <= 0.0 {
            Turn::Before
        } else {
            Turn::Between(dt - (2.0 * tau + dt))
        }
    }));
}

/// Adds readout `i` into `out` `(coil, sample)`; `cycles` is the concomitant phase per segment.
#[allow(clippy::too_many_arguments)]
pub(super) fn add(
    p: &Program,
    g: &Graph,
    grid: &Grid,
    block: &Block,
    i: usize,
    cycles: &[Vec<f64>],
    coils: &[C32],
    (phases, steps): (&mut PhasesX, &mut Steps),
    out: &mut [C32],
) {
    let r = &p.readouts[i];
    let first: usize = p.readouts[..i].iter().map(|r| r.t_s.len()).sum();
    let (ns, total) = (r.t_s.len(), p.samples());
    let padded = ns.next_multiple_of(LANES);
    let (cells, w) = (grid.cells.0 * grid.cells.1, grid.cells.1);
    let nc = coils.len() / (block.poses.count() * cells);
    let coils = &coils[block.pose * nc * cells..][..nc * cells];
    let pose = block.poses.current(block.pose);
    let z0 = grid.position(0, 0)[2];
    let n = block.cell.len();
    // Referred to the receiver's phase and a quarter turn: a pulse and an ADC of equal phase give
    // a real positive free induction decay.
    let demodulate = C64::from_polar(1.0, std::f64::consts::FRAC_PI_2 - r.phase_rad);
    let kept = steps.keep(block, grid, r.dwell_s);
    let mut y_phase = vec![C32::default(); ns];
    let mut lanes = Course::new(padded);
    let mut row = Split::zeros(nc * padded);
    let mut sensitivity = vec![[[0f32; LANES]; 2]; nc];
    let mut turned = Vec::with_capacity(ns);
    for seen in &g.seen[i] {
        let k: Vec<[f64; 3]> =
            r.q.iter()
                .map(|q| std::array::from_fn(|a| seen.k[a] + q[a]))
                .collect();
        let half = grid.mirror_mm * 1e-3;
        let weight: Vec<f32> =
            r.q.iter()
                .zip(&k)
                .map(|(&q, k)| {
                    let both = if half > 0.0 {
                        2.0 * (TAU * k[2] * half).cos()
                    } else {
                        1.0
                    };
                    let q = pose.map_or(q, |p| p.turned(q));
                    (grid.response(std::array::from_fn(|a| seen.own[a] + q[a])) * both) as f32
                })
                .collect();
        // `k.(R r + d) = (R^T k).r + k.d`, so a moved object is still separable on its own grid.
        // Off the isocentre, a z moment that changes over the samples needs a phase per sample.
        let varies = z0 != 0.0 && k.iter().any(|v| v[2] != k[0][2]);
        let shift: Option<Vec<C32>> = (pose.is_some() || varies).then(|| {
            k.iter()
                .map(|&k| {
                    phasor(pose.map_or(k[2] * z0, |p| {
                        p.turned(k)[2] * z0 + (0..3).map(|d| k[d] * p.d[d]).sum::<f64>()
                    }))
                })
                .collect()
        });
        let z_fixed = if shift.is_none() { z0 } else { 0.0 };
        // A nonlinear gradient encodes every cell off its own position: a phase per cell and
        // sample, of the moment in the scanner's frame.
        let scanner_k = block.displaced(block.pose, 0).map(|_| k.clone());
        let k: Vec<[f64; 3]> = match pose {
            Some(p) => k.iter().map(|&k| p.turned(k)).collect(),
            None => k,
        };
        let x_phase = phases.of(grid, &k);
        turns(r, seen.tau, &mut turned);
        let amp = &block.amp[(3 * seen.state as usize + seen.from as usize) * n..][..n];
        for (y, range) in &block.rows {
            row.clear();
            let mut there = range.clone().filter(|&j| {
                C64::new(f64::from(amp[j].re), f64::from(amp[j].im)).norm_sqr() != 0.0
            });
            loop {
                let mut cell = [0; LANES];
                let mut count = 0;
                for (to, j) in cell.iter_mut().zip(&mut there) {
                    (*to, count) = (j, count + 1);
                }
                if count == 0 {
                    break;
                }
                let cell = &cell[..count];
                lanes.reset();
                for (l, &j) in cell.iter().enumerate() {
                    lanes.x[l] = block.cell[j] % w * padded;
                    for (c, s) in sensitivity.iter_mut().enumerate() {
                        let m = coils[c * cells + block.cell[j]];
                        (s[0][l], s[1][l]) = (m.re, m.im);
                    }
                }
                // Lanes without a cell add zeros.
                for s in sensitivity.iter_mut().flatten() {
                    s[count..].fill(0.0);
                }
                for (s, c) in r.segments.iter().zip(cycles) {
                    for (l, &j) in cell.iter().enumerate() {
                        let weighting = block.weighting(j, seen.b, &seen.bt);
                        let size = f64::from(block.pd[j]) * (-weighting * block.adc[j]).exp();
                        let extra = grid.concomitant.map_or(0.0, |axis| {
                            concomitant_hz(s.grad, block.r[j], grid.field_t, axis)
                        });
                        let (t0, tau0) = (r.t_s[s.first], seen.tau + r.t_s[s.first]);
                        let turns = c[j]
                            + extra * (t0 - s.mid_s)
                            + block.f_hz[j] * tau0
                            + z_fixed * k[s.first][2];
                        let decay = (-t0 / block.t2[j] - tau0.abs() * block.r2_prime[j]).exp();
                        let a = C64::new(f64::from(amp[j].re), f64::from(amp[j].im));
                        let by = match kept {
                            true => steps.of[j],
                            false => step(block, j, block.f_hz[j] + extra, r.dwell_s),
                        };
                        let z =
                            a * demodulate * C64::from_polar(size * decay, -TAU * turns.fract());
                        lanes.set(l, z, by, block.r2_prime[j]);
                    }
                    course(&mut lanes, &turned, s.first..s.end);
                }
                if !block.spread.is_empty() {
                    for (m, t) in r.t_s.iter().enumerate() {
                        for (l, &j) in cell.iter().enumerate() {
                            let left = dephased(block.spread[j], seen.tau + t) as f32;
                            lanes.scale(m, l, left);
                        }
                    }
                }
                let off = scanner_k.as_ref().map(|k| {
                    let mut out = Split::zeros(LANES * padded);
                    for (l, &j) in cell.iter().enumerate() {
                        let d = block.displaced(block.pose, j).unwrap_or([0.0; 3]);
                        for (m, k) in k.iter().enumerate() {
                            out.set(l * padded + m, phasor((0..3).map(|a| k[a] * d[a]).sum()));
                        }
                    }
                    out
                });
                gather(&lanes, count, x_phase, off.as_ref(), &sensitivity, &mut row);
            }
            let u = grid.position(*y, 0)[1];
            for (m, k_now) in k.iter().enumerate() {
                y_phase[m] = match m {
                    1.. if k_now[1].to_bits() == k[m - 1][1].to_bits() => y_phase[m - 1],
                    _ => phasor(k_now[1] * u),
                };
            }
            if let Some(shift) = &shift {
                for (y, s) in y_phase.iter_mut().zip(shift) {
                    *y *= s;
                }
            }
            for c in 0..nc {
                let out = &mut out[c * total + first..][..ns];
                for (m, ((o, e), s)) in out.iter_mut().zip(&y_phase).zip(&weight).enumerate() {
                    *o += row.at(c * padded + m) * e * *s;
                }
            }
        }
    }
}
