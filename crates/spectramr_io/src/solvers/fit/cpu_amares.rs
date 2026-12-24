//! [`Amares`] on host slices; `fit_amares.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::cpu::{PIVOT, factor, substitute};
use super::cpu_amares_sums::{Wave, gram, project};
use super::jobs::{Amares, MAX_LINES, reason};
use crate::core::error::Result;
use multiversion::multiversion;
use num_complex::Complex64 as C64;
use std::cell::RefCell;
use std::f64::consts::{PI, TAU};

/// Largest number of free parameters.
const Q: usize = 4 * MAX_LINES;
type Matrix = [[f64; Q]; Q];

/// The table: per line and quantity (amplitude, frequency, linewidth, phase) the free slot,
/// ratio and offset; then per slot the lower bound, upper bound and start.
struct Lines<'a> {
    k: usize,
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

const I: C64 = C64::new(0.0, 1.0);

/// `||f(x) - z||^2`, with `J^T J` (lower) and `J^T r`. A column of the Jacobian is a constant
/// times `t^p` times a line, so `J^T J` needs no pass over the samples.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn assemble(
    lines: &Lines,
    x: &[f64; Q],
    data: (&[f64], f64, f64),
    a: &mut Matrix,
    g: &mut [f64; Q],
) -> f64 {
    (*a, *g) = ([[0.0; Q]; Q], [0.0; Q]);
    let mut waves = [Wave::default(); MAX_LINES];
    // By amplitude, frequency, linewidth and phase.
    let mut columns = [[(C64::ZERO, 0); 4]; MAX_LINES];
    for (r, (w, column)) in waves.iter_mut().zip(&mut columns).enumerate().take(lines.k) {
        let [amp, f, width, phase] = std::array::from_fn(|j| lines.value(x, r, j));
        *w = Wave {
            amp,
            f,
            width,
            phase,
        };
        *column = [
            (C64::new(1.0, 0.0), 0),
            (I * (TAU * amp), 1),
            (C64::new(-PI * amp, 0.0), 1),
            (I * amp, 0),
        ];
    }
    let waves = &waves[..lines.k];
    let (z, t0, dt) = data;
    let span = (z.len() / 2, t0, dt);
    gram(waves, &columns, span, |(r, i), (o, j), v| {
        let ((s, left, _), (l, right, _)) = (lines.tie(r, i), lines.tie(o, j));
        let v = left * right * v;
        if r == o {
            if s >= l {
                a[s][l] += v;
            }
        } else {
            // The transpose is the same entry when both columns share a slot.
            a[s.max(l)][s.min(l)] += if s == l { 2.0 * v } else { v };
        }
    });
    let mut sums = [[C64::ZERO; 2]; MAX_LINES];
    let rr = project(waves, data, &mut sums);
    for (r, (column, sums)) in columns.iter().zip(&sums).enumerate().take(lines.k) {
        for (j, &(beta, p)) in column.iter().enumerate() {
            let (s, ratio, _) = lines.tie(r, j);
            g[s] += ratio * (beta.conj() * sums[p]).re;
        }
    }
    rr
}

/// Amplitudes and phases of every line by linear least squares at the starting frequencies and
/// linewidths, written into the slots that are their own source.
fn linear_start(lines: &Lines, x: &mut [f64; Q], data: (&[f64], f64, f64)) {
    let m = 2 * lines.k;
    let (mut n, mut b) = ([[0.0; Q]; Q], [0.0; Q]);
    let mut waves = [Wave::default(); MAX_LINES];
    for (r, w) in waves.iter_mut().enumerate().take(lines.k) {
        (w.f, w.width) = (lines.value(x, r, 1), lines.value(x, r, 2));
    }
    let waves = &waves[..lines.k];
    // The real and imaginary parts of each complex amplitude.
    let columns = [[(C64::new(1.0, 0.0), 0), (I, 0)]; MAX_LINES];
    let (z, t0, dt) = data;
    gram(
        waves,
        &columns,
        (z.len() / 2, t0, dt),
        |(r, i), (o, j), v| {
            let (row, col) = (2 * r + i, 2 * o + j);
            if row >= col {
                n[row][col] = v;
            }
        },
    );
    // At zero amplitude the residual is `-z`.
    let mut sums = [[C64::ZERO; 2]; MAX_LINES];
    project(waves, data, &mut sums);
    for (r, sums) in sums.iter().enumerate().take(lines.k) {
        (b[2 * r], b[2 * r + 1]) = (-sums[0].re, -sums[0].im);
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
