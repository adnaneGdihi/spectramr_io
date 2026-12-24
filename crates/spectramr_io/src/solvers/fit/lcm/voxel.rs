//! [`Lcm`] on host slices: a bounded Levenberg-Marquardt descent per voxel. `fit_lcm.cu` holds the
//! same arithmetic.

use super::super::cpu::dot;
use super::super::jobs::reason;
use super::model::Rows;
use super::normal::{Normal, penalties};
use super::{Lcm, LcmTable};
use crate::core::error::Result;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, same};
use multiversion::multiversion;
use num_complex::Complex64 as C64;
use std::cell::RefCell;
use std::f64::consts::TAU;

/// Least pivot of the equilibrated normal matrix.
const PIVOT: f64 = 1e-12;

/// The bounds of unknown `j`.
fn bounds(job: &Lcm, j: usize) -> (f64, f64) {
    match j / job.k {
        0 => (0.0, f64::INFINITY),
        1 => (-job.reach, job.reach),
        2 => (0.0, job.widest),
        _ => (f64::NEG_INFINITY, f64::INFINITY),
    }
}

/// Cholesky of the equilibrated `a`, lower part, in place, with the scaling in `d`. An unknown that
/// is not free leaves the system.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn factor(a: &mut [f64], free: &[bool], d: &mut [f64]) -> bool {
    let q = d.len();
    for j in 0..q {
        d[j] = if free[j] {
            1.0 / a[j * q + j].sqrt()
        } else {
            0.0
        };
        if !d[j].is_finite() {
            return false;
        }
    }
    for j in 0..q {
        for l in 0..j {
            a[j * q + l] *= d[j] * d[l];
        }
        a[j * q + j] = 1.0;
        let (above, row) = a.split_at_mut(j * q);
        for l in 0..j {
            let v = row[l] - dot(&row[..l], &above[l * q..][..l]);
            row[l] = v / above[l * q + l];
        }
        let pivot = row[j] - dot(&row[..j], &row[..j]);
        if pivot.is_nan() || pivot <= PIVOT {
            return false;
        }
        row[j] = pivot.sqrt();
    }
    true
}

/// `b <- D L^-H L^-1 D b`.
fn substitute(l: &[f64], d: &[f64], b: &mut [f64]) {
    let q = d.len();
    for j in 0..q {
        b[j] = (b[j] * d[j] - dot(&l[j * q..][..j], &b[..j])) / l[j * q + j];
    }
    for j in (0..q).rev() {
        b[j] /= l[j * q + j];
        let v = b[j];
        b[..j]
            .iter_mut()
            .zip(&l[j * q..])
            .for_each(|(b, l)| *b -= l * v);
        b[j] *= d[j];
    }
}

/// The diagonal of the inverse, from the rows of `L^-1` in `w`.
fn variances(l: &[f64], d: &[f64], w: &mut [f64], out: &mut [f64]) {
    let q = d.len();
    out.fill(0.0);
    w.fill(0.0);
    for i in 0..q {
        let (done, row) = w.split_at_mut(i * q);
        row[i] = 1.0;
        for j in 0..i {
            let f = l[i * q + j];
            let above = &done[j * q..][..=j];
            row[..=j]
                .iter_mut()
                .zip(above)
                .for_each(|(r, a)| *r -= f * a);
        }
        let inv = 1.0 / l[i * q + i];
        for (v, o) in row[..=i].iter_mut().zip(out.iter_mut()) {
            *v *= inv;
            *o += *v * *v;
        }
    }
    out.iter_mut().zip(d).for_each(|(o, d)| *o *= d * d);
}

struct Work {
    job: Lcm,
    rows: Rows,
    now: Normal,
    next: Normal,
    b: Vec<f64>,
    w: Vec<f64>,
    d: Vec<f64>,
    free: Vec<bool>,
    curve: Vec<C64>,
}

impl Work {
    fn new(job: &Lcm) -> Self {
        let q = job.unknowns();
        Work {
            job: *job,
            rows: Rows::new(job),
            now: Normal::new(q),
            next: Normal::new(q),
            b: vec![0.0; q * q],
            w: vec![0.0; q * q],
            d: vec![0.0; q],
            free: vec![false; q],
            curve: vec![C64::ZERO; if job.curve { job.n } else { 0 }],
        }
    }
}

/// Which unknowns may move: not those a bound holds against the gradient, nor those that do not
/// change the fit (the shift and broadening of an absent signal, an unused slope).
fn set_free(job: &Lcm, x: &[f64], n: &Normal, free: &mut [bool]) {
    let q = x.len();
    for j in 0..q {
        let (lo, hi) = bounds(job, j);
        let held = (x[j] <= lo && n.g[j] >= 0.0) || (x[j] >= hi && n.g[j] <= 0.0);
        let slope = j == 3 * job.k + 1 && job.sd[2] == 0.0;
        free[j] = !held && !slope && n.a[j * q + j] > 1e-30;
    }
}

/// One voxel; the planes are those of [`Lcm::planes`].
fn voxel(work: &mut Work, t: &LcmTable, sample: impl Fn(usize) -> C32, out: &mut [C32]) {
    let Work {
        job,
        rows,
        now,
        next,
        b,
        w,
        d,
        free,
        curve,
    } = work;
    let (job, k, q) = (&*job, job.k, job.unknowns());
    let real = |v: f64| C32::new(v as f32, 0.0);
    let last = 6 * k + 1 + usize::from(job.window.is_some());
    out.fill(C32::new(f32::NAN, f32::NAN));
    let fail = |out: &mut [C32], why: f64, iterations: u32| {
        out[last + 1] = C32::default();
        out[last + 2] = real(why);
        out[last + 3] = real(f64::from(iterations));
    };
    let mut peak = 0.0f64;
    let mut finite = true;
    for (n, y) in rows.y.iter_mut().enumerate() {
        let v = sample(n);
        *y = C64::new(v.re.into(), v.im.into());
        finite &= v.is_finite();
        peak = peak.max(y.norm());
    }
    if !(finite && peak > 0.0) {
        return fail(out, reason::NO_SIGNAL, 0);
    }
    rows.y.iter_mut().for_each(|y| *y /= peak);
    let mut x = vec![0.0; q];
    let energy = rows.start(job, t, &mut x);
    if energy <= 0.0 {
        return fail(out, reason::NO_SIGNAL, 0);
    }
    let clip = |x: &mut [f64]| {
        (0..3 * k).for_each(|j| {
            let (lo, hi) = bounds(job, j);
            x[j] = x[j].max(lo).min(hi);
        });
    };
    clip(&mut x);
    let rows_n = job.effective();
    rows.assemble(job, t, &x, now);
    let mut cost = penalties(job, &x, now);
    let (mut lam, mut nu) = (1e-3, 2.0);
    let (mut iterations, mut converged) = (0, false);
    while iterations < job.max_iter {
        let e = now.rr + cost[0];
        set_free(job, &x, now, free);
        let cosine = (0..q).filter(|&j| free[j]).fold(0.0f64, |m, j| {
            m.max(now.g[j].abs() / (now.a[j * q + j] * e).sqrt())
        });
        if e <= 1e-24 * energy || cosine <= job.gtol {
            converged = true;
            break;
        }
        iterations += 1;
        // Rows of what is held become those of the identity.
        for i in 0..q {
            for j in 0..=i {
                let on = free[i] && free[j];
                b[i * q + j] = if on { now.a[i * q + j] } else { 0.0 };
            }
            b[i * q + i] *= 1.0 + lam;
        }
        if !factor(b, free, d) {
            (lam, nu) = (lam * nu, 2.0 * nu);
            continue;
        }
        let mut trial: Vec<f64> = now.g.iter().map(|g| -g).collect();
        substitute(b, d, &mut trial);
        (0..q).for_each(|j| trial[j] = if free[j] { x[j] + trial[j] } else { x[j] });
        clip(&mut trial);
        let (mut small, mut size, mut predicted) = (0.0, 0.0, 0.0);
        for j in (0..q).filter(|&j| free[j]) {
            let (step, a) = (trial[j] - x[j], now.a[j * q + j]);
            small += a * step * step;
            size += a * x[j] * x[j];
            predicted += step * (lam * a * step - now.g[j]);
        }
        if small.sqrt() <= job.xtol * (size.sqrt() + job.xtol) {
            converged = true;
            break;
        }
        rows.assemble(job, t, &trial, next);
        let tried = penalties(job, &trial, next);
        // The descent of n ln E + priors, in the unit of E.
        let gain = e / rows_n * (rows_n * (e / (next.rr + tried[0])).ln() + cost[1] - tried[1]);
        if gain > 0.0 {
            let rho = if predicted > 0.0 {
                gain / predicted
            } else {
                0.0
            };
            lam *= (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            nu = 2.0;
            std::mem::swap(now, next);
            (x, cost) = (trial, tried);
        } else {
            (lam, nu) = (lam * nu, 2.0 * nu);
        }
    }
    if !converged {
        return fail(out, reason::MAX_ITER, iterations);
    }
    // The strongest signal must be inside its bounds; one that is absent may sit on them.
    let top = (0..k).fold(0, |m, j| if x[j] > x[m] { j } else { m });
    if x[k + top].abs() >= job.reach || x[2 * k + top] >= job.widest {
        return fail(out, reason::BOUND, iterations);
    }
    set_free(job, &x, now, free);
    // An amplitude held at 0 still has an uncertainty.
    free[..k].fill(true);
    for i in 0..q {
        for j in 0..=i {
            let on = free[i] && free[j];
            b[i * q + j] = if on { now.a[i * q + j] } else { 0.0 };
        }
    }
    let moving = free.iter().filter(|f| **f).count() as f64;
    if x[top] <= 0.0 || now.rr.is_nan() || now.rr > job.limit * energy || !factor(b, free, d) {
        return fail(out, reason::POOR_FIT, iterations);
    }
    let noise = now.rr / (rows_n - moving).max(1.0);
    let mut var = vec![0.0; q];
    variances(b, d, w, &mut var);
    for m in 0..k {
        let unit = peak / t.norms[m];
        out[m] = real(x[m] * unit);
        for (j, scale) in [unit, 1.0, 1.0].into_iter().enumerate() {
            let at = j * k + m;
            if j > 0 {
                out[at] = real(x[at]);
            }
            if free[at] {
                out[3 * k + 3 * m + j] = real((noise * var[at]).sqrt() * scale);
            }
        }
    }
    let phase = x[3 * k];
    out[6 * k] = real(phase - TAU * (phase / TAU).round());
    if job.window.is_some() {
        out[6 * k + 1] = real(x[3 * k + 1]);
    }
    out[last] = real(now.rr.sqrt() * peak);
    out[last + 1] = real(1.0);
    out[last + 2] = real(0.0);
    out[last + 3] = real(f64::from(iterations));
    if job.curve {
        rows.curve(job, t, &x, curve);
        for (o, c) in out[last + 4..].iter_mut().zip(curve.iter()) {
            *o = C32::new((c.re * peak) as f32, (c.im * peak) as f32);
        }
    }
}

thread_local! {
    /// The buffers of the last job of this thread; `voxel` overwrites all of them.
    static WORK: RefCell<Option<Work>> = const { RefCell::new(None) };
}

pub fn run(s: &CpuSpace, job: &Lcm, table: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    same("series", n, job.n * job.h_w)?;
    same("table", table.len(), job.table_len())?;
    let t = LcmTable::of(job, table);
    let work = job.rows() * job.unknowns().pow(2) * 10;
    s.pixels((job.planes(), job.h_w), out, work, |item, px, v| {
        let series = &y[item * n..][..n];
        WORK.with_borrow_mut(|held| {
            if held.as_ref().is_none_or(|w| w.job != *job) {
                *held = None;
            }
            let work = held.get_or_insert_with(|| Work::new(job));
            voxel(work, &t, |k| series[k * job.h_w + px], v);
        })
    })
}
