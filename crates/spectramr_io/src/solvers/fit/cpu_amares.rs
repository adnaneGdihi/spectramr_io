//! [`Amares`] on host slices; `fit_amares.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::cpu::{PIVOT, accumulate, factor, substitute};
use super::jobs::{Amares, MAX_LINES, reason};
use crate::core::error::Result;
use multiversion::multiversion;
use std::cell::RefCell;
use std::f64::consts::{PI, TAU};

/// Largest number of free parameters.
const Q: usize = 4 * MAX_LINES;
type Matrix = [[f64; Q]; Q];

/// The table: per line and quantity (amplitude, frequency, linewidth, phase) the free slot,
/// ratio and offset; then per slot the lower bound, upper bound and start.
struct Lines<'a> {
    k: usize,
    q: usize,
    map: &'a [f64],
    lo: &'a [f64],
    hi: &'a [f64],
    start: &'a [f64],
}

impl<'a> Lines<'a> {
    fn new(job: &Amares, table: &'a [f64]) -> Self {
        let (map, rest) = table.split_at(12 * job.k);
        Self {
            k: job.k,
            q: job.q,
            map,
            lo: &rest[..job.q],
            hi: &rest[Q..Q + job.q],
            start: &rest[2 * Q..2 * Q + job.q],
        }
    }

    /// Slot, ratio and offset of quantity `j` of line `r`.
    #[inline(always)]
    fn tie(&self, r: usize, j: usize) -> (usize, f64, f64) {
        let t = &self.map[3 * (4 * r + j)..][..3];
        (t[0] as usize, t[1], t[2])
    }

    #[inline(always)]
    fn value(&self, x: &[f64; Q], r: usize, j: usize) -> f64 {
        let (s, ratio, delta) = self.tie(r, j);
        ratio * x[s] + delta
    }
}

/// Samples between restarts of the recurrence of a line, and the width of the sums.
const BLOCK: usize = 32;

/// `||f(x) - z||^2`, with `J^T J` (lower) and `J^T r`. A damped line is a geometric series in the
/// sample: one `exp` and `sincos` per block, then one complex product per sample.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn assemble(
    lines: &Lines,
    x: &[f64; Q],
    (z, t0, dt): (&[f64], f64, f64),
    a: &mut Matrix,
    g: &mut [f64; Q],
) -> f64 {
    let q = lines.q;
    (*a, *g) = ([[0.0; Q]; Q], [0.0; Q]);
    let mut p = [[0.0; 4]; MAX_LINES];
    let mut steps = [(0.0, 0.0); MAX_LINES];
    for (r, (p, step)) in p.iter_mut().zip(&mut steps).enumerate().take(lines.k) {
        for (j, p) in p.iter_mut().enumerate() {
            *p = lines.value(x, r, j);
        }
        let (sin, cos) = (TAU * p[1] * dt).sin_cos();
        let decay = (-PI * p[2] * dt).exp();
        *step = (decay * cos, decay * sin);
    }
    let mut rr = 0.0;
    for (block, z) in z.chunks(2 * BLOCK).enumerate() {
        let n = z.len() / 2;
        // The real parts of the block, then the imaginary ones; rows past `n` stay 0.
        let mut jac = [[0.0; 2 * BLOCK]; Q];
        let mut res = [0.0; 2 * BLOCK];
        let times: [f64; BLOCK] = std::array::from_fn(|i| t0 + dt * (block * BLOCK + i) as f64);
        for (i, zn) in z.as_chunks::<2>().0.iter().enumerate() {
            (res[i], res[BLOCK + i]) = (-zn[0], -zn[1]);
        }
        for (r, &[amp, f, width, phase]) in p.iter().enumerate().take(lines.k) {
            let decay = (-PI * width * times[0]).exp();
            let (sin, cos) = (TAU * f * times[0] + phase).sin_cos();
            let (mut ur, mut ui) = ([0.0; BLOCK], [0.0; BLOCK]);
            let (mut re, mut im) = (decay * cos, decay * sin);
            let (wr, wi) = steps[r];
            for i in 0..n {
                (ur[i], ui[i]) = (re, im);
                (re, im) = (re * wr - im * wi, re * wi + im * wr);
            }
            for i in 0..BLOCK {
                res[i] += amp * ur[i];
                res[BLOCK + i] += amp * ui[i];
            }
            for j in 0..4 {
                let (s, ratio, _) = lines.tie(r, j);
                let (re, im) = jac[s].split_at_mut(BLOCK);
                for i in 0..BLOCK {
                    let (sr, si, t) = (amp * ur[i], amp * ui[i], times[i]);
                    let [dr, di] = match j {
                        0 => [ur[i], ui[i]],
                        1 => [-TAU * t * si, TAU * t * sr],
                        2 => [-PI * t * sr, -PI * t * si],
                        _ => [-si, sr],
                    };
                    re[i] += ratio * dr;
                    im[i] += ratio * di;
                }
            }
        }
        rr += accumulate(&jac[..q], &res, a, g);
    }
    rr
}

/// Amplitudes and phases of every line by linear least squares at the starting frequencies and
/// linewidths, written into the slots that are their own source.
fn linear_start(lines: &Lines, x: &mut [f64; Q], (z, t0, dt): (&[f64], f64, f64)) {
    let m = 2 * lines.k;
    let (mut n, mut b) = ([[0.0; Q]; Q], [0.0; Q]);
    for (i, zi) in z.as_chunks::<2>().0.iter().enumerate() {
        let t = t0 + dt * i as f64;
        let mut jac = [[0.0; Q]; 2];
        for r in 0..lines.k {
            let (f, width) = (lines.value(x, r, 1), lines.value(x, r, 2));
            let decay = (-PI * width * t).exp();
            let (sin, cos) = (TAU * f * t).sin_cos();
            let (ur, ui) = (decay * cos, decay * sin);
            (jac[0][2 * r], jac[0][2 * r + 1]) = (ur, -ui);
            (jac[1][2 * r], jac[1][2 * r + 1]) = (ui, ur);
        }
        for c in 0..2 {
            for j in 0..m {
                b[j] += jac[c][j] * zi[c];
                for l in 0..=j {
                    n[j][l] += jac[c][j] * jac[c][l];
                }
            }
        }
    }
    let Some(d) = factor(&mut n, m, PIVOT) else {
        return;
    };
    substitute(&n, &d, &mut b, m);
    for r in 0..lines.k {
        let found = [b[2 * r].hypot(b[2 * r + 1]), b[2 * r + 1].atan2(b[2 * r])];
        for (j, v) in [0, 3].into_iter().zip(found) {
            let (s, ratio, delta) = lines.tie(r, j);
            // Only a line that holds the slot itself may start it.
            if ratio == 1.0 && delta == 0.0 {
                x[s] = v;
            }
        }
    }
}

/// One voxel; `out` holds `4 k` maps, `4 k` standard deviations, `residual, valid, reason, iterations`.
fn voxel<F: Fn(usize) -> C32>(
    job: &Amares,
    table: &[f64],
    z: &mut [f64],
    sample: F,
    out: &mut [C32],
) {
    let (k, q) = (job.k, job.q);
    let lines = Lines::new(job, table);
    let real = |v: f64| C32::new(v as f32, 0.0);
    out.fill(C32::new(f32::NAN, f32::NAN));
    let last = 8 * k;
    let fail = |out: &mut [C32], why: f64, iterations: u32| {
        out[last + 1] = C32::default();
        out[last + 2] = C32::new(why as f32, 0.0);
        out[last + 3] = C32::new(iterations as f32, 0.0);
    };
    let mut scale = 0.0f64;
    for (n, zn) in z.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let v = sample(job.skip + n);
        (zn[0], zn[1]) = (f64::from(v.re), f64::from(v.im));
        scale = scale.max(zn[0].hypot(zn[1]));
    }
    let finite = z.iter().all(|v| v.is_finite());
    if !(finite && scale > 0.0) {
        return fail(out, reason::NO_SIGNAL, 0);
    }
    z.iter_mut().for_each(|v| *v /= scale);
    let zz: f64 = z.iter().map(|v| v * v).sum();
    let data = (&*z, job.dt * job.skip as f64, job.dt);
    let mut x = [0.0; Q];
    x[..q].copy_from_slice(lines.start);
    linear_start(&lines, &mut x, data);
    let clip = |x: &mut [f64; Q]| {
        (0..q).for_each(|j| x[j] = x[j].max(lines.lo[j]).min(lines.hi[j]));
    };
    clip(&mut x);
    let (mut a, mut g) = ([[0.0; Q]; Q], [0.0; Q]);
    let mut rr = assemble(&lines, &x, data, &mut a, &mut g);
    let (mut at, mut gt) = (a, g);
    let (mut lam, mut nu) = (1e-3, 2.0);
    let (mut iterations, mut converged) = (0, false);
    while iterations < job.max_iter {
        let cosine = (0..q).fold(0.0f64, |m, j| m.max(g[j].abs() / (a[j][j] * rr).sqrt()));
        if rr <= 1e-24 * zz || cosine <= job.gtol {
            converged = true;
            break;
        }
        iterations += 1;
        let mut b = a;
        (0..q).for_each(|j| b[j][j] += lam * a[j][j]);
        let Some(d) = factor(&mut b, q, PIVOT) else {
            (lam, nu) = (lam * nu, 2.0 * nu);
            continue;
        };
        let mut step = g.map(|g| -g);
        substitute(&b, &d, &mut step, q);
        let mut trial = x;
        (0..q).for_each(|j| trial[j] += step[j]);
        clip(&mut trial);
        let (mut small, mut size, mut predicted) = (0.0, 0.0, 0.0);
        for j in 0..q {
            let d = trial[j] - x[j];
            small += a[j][j] * d * d;
            size += a[j][j] * x[j] * x[j];
            predicted += d * (lam * a[j][j] * d - g[j]);
        }
        if small.sqrt() <= job.xtol * (size.sqrt() + job.xtol) {
            converged = true;
            break;
        }
        let next = assemble(&lines, &trial, data, &mut at, &mut gt);
        if next < rr {
            let rho = if predicted > 0.0 {
                (rr - next) / predicted
            } else {
                0.0
            };
            lam *= (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            nu = 2.0;
            (x, rr, a, g) = (trial, next, at, gt);
        } else {
            (lam, nu) = (lam * nu, 2.0 * nu);
        }
    }
    if !(0..q).all(|j| x[j] > lines.lo[j] && x[j] < lines.hi[j]) {
        return fail(out, reason::BOUND, iterations);
    }
    if !converged {
        return fail(out, reason::MAX_ITER, iterations);
    }
    let Some(d) = factor(&mut a, q, PIVOT) else {
        return fail(out, reason::POOR_FIT, iterations);
    };
    if rr.is_nan() || rr > job.limit * zz {
        return fail(out, reason::POOR_FIT, iterations);
    }
    // The Cramer-Rao variance of each free slot, the noise estimated from the residual.
    let noise = rr / (z.len() - q) as f64;
    let mut var = [0.0; Q];
    for j in 0..q {
        let mut e = [0.0; Q];
        e[j] = 1.0;
        substitute(&a, &d, &mut e, q);
        var[j] = noise * e[j];
    }
    for r in 0..k {
        let mut p = [0.0; 4];
        let mut v = [0.0; 4];
        for j in 0..4 {
            let (s, ratio, delta) = lines.tie(r, j);
            (p[j], v[j]) = (ratio * x[s] + delta, ratio * ratio * var[s]);
        }
        // A negative amplitude is the opposite phase.
        if p[0] < 0.0 {
            (p[0], p[3]) = (-p[0], p[3] + PI);
        }
        p[3] -= TAU * (p[3] / TAU).round();
        (p[0], v[0]) = (p[0] * scale, v[0] * scale * scale);
        for j in 0..4 {
            out[j * k + r] = real(p[j]);
            out[4 * k + 4 * r + j] = real(v[j].sqrt());
        }
    }
    out[last] = real(rr.sqrt() * scale);
    out[last + 1] = real(1.0);
    out[last + 2] = real(0.0);
    out[last + 3] = real(f64::from(iterations));
}

thread_local! {
    /// One voxel's samples; `voxel` overwrites all of them.
    static SERIES: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

pub fn run(s: &CpuSpace, job: &Amares, table: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    same("series", n, job.e * job.h_w)?;
    same("table", table.len(), job.table_len())?;
    let rows = 2 * (job.e - job.skip);
    let work = rows * job.q * job.q * (1 + job.max_iter.min(10) as usize);
    s.pixels((job.planes(), job.h_w), out, work, |item, px, v| {
        let series = &y[item * n..][..n];
        SERIES.with_borrow_mut(|z| {
            z.resize(rows, 0.0);
            voxel(job, table, z, |k| series[k * job.h_w + px], v);
        })
    })
}
