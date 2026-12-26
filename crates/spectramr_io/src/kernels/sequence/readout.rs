//! The samples of one readout from a block of cells: per coherence, the time course of each cell
//! times the x phase, summed along the row, then the y phase of the row.

use super::field::concomitant_hz;
use super::graph::Graph;
use super::propagate::Block;
use super::{C32, C64, Grid, dephased};
use crate::pulseq::Program;
use std::f64::consts::TAU;

/// Per-sample phasors `exp(-2 pi i k_n u)` of one coordinate.
fn phasors(k: &[[f64; 3]], axis: usize, u: f64, out: &mut [C32]) {
    for (o, k) in out.iter_mut().zip(k) {
        let (s, c) = (-TAU * (k[axis] * u).fract()).sin_cos();
        *o = C32::new(c as f32, s as f32);
    }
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
    out: &mut [C32],
) {
    let r = &p.readouts[i];
    let first: usize = p.readouts[..i].iter().map(|r| r.t_s.len()).sum();
    let (ns, total) = (r.t_s.len(), p.samples());
    let (cells, w) = (grid.cells.0 * grid.cells.1, grid.cells.1);
    let poses = block.poses.count();
    let nc = coils.len() / (poses * cells);
    let coils = &coils[block.pose * nc * cells..][..nc * cells];
    let pose = block.poses.current(block.pose);
    let z0 = grid.position(0, 0)[2];
    let n = block.cell.len();
    let zero = C32::new(0.0, 0.0);
    // Referred to the receiver's phase and a quarter turn: a pulse and an ADC of equal phase give
    // a real positive free induction decay.
    let demodulate = C64::from_polar(1.0, std::f64::consts::FRAC_PI_2 - r.phase_rad);
    let mut x_phase = vec![zero; w * ns];
    let mut y_phase = vec![zero; ns];
    let (mut re, mut im) = (vec![0f32; ns], vec![0f32; ns]);
    let mut row = vec![zero; nc * ns];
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
                    let turns = pose.map_or(k[2] * z0, |p| {
                        p.turned(k)[2] * z0 + (0..3).map(|d| k[d] * p.d[d]).sum::<f64>()
                    });
                    let (s, c) = (-TAU * turns.fract()).sin_cos();
                    C32::new(c as f32, s as f32)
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
        for x in 0..w {
            phasors(&k, 0, grid.position(0, x)[0], &mut x_phase[x * ns..][..ns]);
        }
        let amp = &block.amp[(3 * seen.state as usize + seen.from as usize) * n..][..n];
        for (y, range) in &block.rows {
            row.fill(zero);
            for j in range.clone() {
                let a = C64::new(f64::from(amp[j].re), f64::from(amp[j].im));
                if a.norm_sqr() == 0.0 {
                    continue;
                }
                let weighting = block.weighting(j, seen.b, &seen.bt);
                let size = f64::from(block.pd[j]) * (-weighting * block.adc[j]).exp();
                for (s, c) in r.segments.iter().zip(cycles) {
                    let extra = grid.concomitant.map_or(0.0, |axis| {
                        concomitant_hz(s.grad, block.r[j], grid.field_t, axis)
                    });
                    let f = block.f_hz[j] + extra;
                    let (t0, tau0) = (r.t_s[s.first], seen.tau + r.t_s[s.first]);
                    let turns = c[j]
                        + extra * (t0 - s.mid_s)
                        + block.f_hz[j] * tau0
                        + z_fixed * k[s.first][2];
                    let r2p = block.r2_prime[j];
                    let decay = (-t0 / block.t2[j] - tau0.abs() * r2p).exp();
                    let mut z =
                        a * demodulate * C64::from_polar(size * decay, -TAU * turns.fract());
                    let dt = r.dwell_s;
                    let step = |sign: f64| {
                        C64::from_polar((-dt / block.t2[j] - sign * dt * r2p).exp(), -TAU * f * dt)
                    };
                    let (before, after) = (step(-1.0), step(1.0));
                    for m in s.first..s.end {
                        re[m] = z.re as f32;
                        im[m] = z.im as f32;
                        let tau = seen.tau + r.t_s[m];
                        z *= if tau >= 0.0 {
                            after
                        } else if tau + dt <= 0.0 {
                            before
                        } else {
                            // The echo falls between two samples.
                            after * ((dt - (2.0 * tau + dt)) * r2p).exp()
                        };
                    }
                }
                if let Some(&hz) = block.spread.get(j) {
                    for ((re, im), t) in re.iter_mut().zip(&mut im).zip(&r.t_s) {
                        let left = dephased(hz, seen.tau + t) as f32;
                        *re *= left;
                        *im *= left;
                    }
                }
                let e = &x_phase[block.cell[j] % w * ns..][..ns];
                for ((re, im), e) in re.iter_mut().zip(&mut im).zip(e) {
                    (*re, *im) = (*re * e.re - *im * e.im, *re * e.im + *im * e.re);
                }
                if let (Some(k), Some(d)) = (&scanner_k, block.displaced(block.pose, j)) {
                    for ((re, im), k) in re.iter_mut().zip(&mut im).zip(k) {
                        let turns: f64 = (0..3).map(|a| k[a] * d[a]).sum();
                        let (s, c) = (-TAU * turns.fract()).sin_cos();
                        let (c, s) = (c as f32, s as f32);
                        (*re, *im) = (*re * c - *im * s, *re * s + *im * c);
                    }
                }
                for (c, row) in row.chunks_mut(ns).enumerate() {
                    let m = coils[c * cells + block.cell[j]];
                    for ((o, &re), &im) in row.iter_mut().zip(&re).zip(&im) {
                        o.re += m.re * re - m.im * im;
                        o.im += m.re * im + m.im * re;
                    }
                }
            }
            phasors(&k, 1, grid.position(*y, 0)[1], &mut y_phase);
            if let Some(shift) = &shift {
                for (y, s) in y_phase.iter_mut().zip(shift) {
                    *y *= s;
                }
            }
            for (c, row) in row.chunks(ns).enumerate() {
                let out = &mut out[c * total + first..][..ns];
                for (((o, v), e), s) in out.iter_mut().zip(row).zip(&y_phase).zip(&weight) {
                    *o += v * e * *s;
                }
            }
        }
    }
}
