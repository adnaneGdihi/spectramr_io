//! The refinement and the two coefficients of [`Spectral::separate`] on host slices; `fit_separate.cu`
//! holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::cpu_spectral::{C, NAN, Parts, add, at, cmul, mul, size2, sub, wide, wrap};
use super::jobs::MAX_E;
use super::spectral::Spectral;
use crate::core::error::Result;
use multiversion::multiversion;
use std::f64::consts::TAU;

/// One voxel's model at `(f, R)`: the orthonormal basis of the two columns and the projection.
struct Fit {
    q: [[C; MAX_E]; 2],
    /// `R` of `B = Q R`: `r11`, `r12`, `r22`.
    tri: (f64, C, f64),
    /// `Q^H s`.
    c: [C; 2],
    residual: [C; MAX_E],
    size: f64,
}

#[inline(always)]
fn project(job: &Spectral, p: &Parts, z: &[C; MAX_E], f: f64, rate: f64) -> Fit {
    let e = job.e;
    let mut fit = Fit {
        q: [[[0.0; 2]; MAX_E]; 2],
        tri: (0.0, [0.0; 2], 0.0),
        c: [[0.0; 2]; 2],
        residual: [[0.0; 2]; MAX_E],
        size: 0.0,
    };
    for j in 0..e {
        let (sin, cos) = (TAU * f * p.t[j]).sin_cos();
        let d = (-rate * p.t[j]).exp();
        let phase = [d * cos, d * sin];
        fit.q[0][j] = phase;
        fit.q[1][j] = mul(phase, at(p.a, j));
    }
    let r11 = fit.q[0]
        .iter()
        .take(e)
        .map(|&v| size2(v))
        .sum::<f64>()
        .sqrt();
    for v in fit.q[0].iter_mut().take(e) {
        *v = [v[0] / r11, v[1] / r11];
    }
    let mut r12 = [0.0; 2];
    for j in 0..e {
        r12 = add(r12, cmul(fit.q[0][j], fit.q[1][j]));
    }
    for j in 0..e {
        fit.q[1][j] = sub(fit.q[1][j], mul(r12, fit.q[0][j]));
    }
    let r22 = fit.q[1]
        .iter()
        .take(e)
        .map(|&v| size2(v))
        .sum::<f64>()
        .sqrt();
    for v in fit.q[1].iter_mut().take(e) {
        *v = [v[0] / r22, v[1] / r22];
    }
    fit.tri = (r11, r12, r22);
    for k in 0..2 {
        for j in 0..e {
            fit.c[k] = add(fit.c[k], cmul(fit.q[k][j], z[j]));
        }
    }
    for j in 0..e {
        let model = add(mul(fit.q[0][j], fit.c[0]), mul(fit.q[1][j], fit.c[1]));
        fit.residual[j] = sub(z[j], model);
        fit.size += size2(fit.residual[j]);
    }
    fit
}

/// The Gauss-Newton step of `(f, R)` with the linear coefficients projected out.
#[inline(always)]
fn step(job: &Spectral, p: &Parts, z: &[C; MAX_E], fit: &Fit) -> (f64, f64) {
    let e = job.e;
    let mut d = [[[0.0; 2]; MAX_E]; 2];
    for j in 0..e {
        let model = sub(z[j], fit.residual[j]);
        d[0][j] = [-TAU * p.t[j] * model[1], TAU * p.t[j] * model[0]];
        d[1][j] = [-p.t[j] * model[0], -p.t[j] * model[1]];
    }
    let n = 1 + usize::from(job.fit_rate);
    for d in d.iter_mut().take(n) {
        for q in &fit.q {
            let mut along = [0.0; 2];
            for j in 0..e {
                along = add(along, cmul(q[j], d[j]));
            }
            for j in 0..e {
                d[j] = sub(d[j], mul(along, q[j]));
            }
        }
    }
    let dot = |a: &[C; MAX_E], b: &[C; MAX_E]| (0..e).map(|j| cmul(a[j], b[j])[0]).sum::<f64>();
    let (g0, h00) = (dot(&d[0], &fit.residual), dot(&d[0], &d[0]));
    if !job.fit_rate {
        return (if h00 > 0.0 { g0 / h00 } else { 0.0 }, 0.0);
    }
    let (g1, h11, h01) = (
        dot(&d[1], &fit.residual),
        dot(&d[1], &d[1]),
        dot(&d[0], &d[1]),
    );
    let det = h00 * h11 - h01 * h01;
    if det > 1e-12 * h00 * h11 {
        ((h11 * g0 - h01 * g1) / det, (h00 * g1 - h01 * g0) / det)
    } else {
        (0.0, 0.0)
    }
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize) -> C>(
    job: &Spectral,
    table: &[f64],
    (mut f, rate): (f64, f64),
    sample: F,
    out: &mut [C32],
) {
    let p = Parts::of(job, table);
    out.fill(NAN);
    out[5] = C32::default();
    if f.is_nan() {
        return;
    }
    let mut z = [[0.0; 2]; MAX_E];
    for (j, z) in z.iter_mut().take(job.e).enumerate() {
        *z = sample(j);
    }
    let mut rate = p.rates[rate as usize];
    let mut fit = project(job, &p, &z, f, rate);
    for _ in 0..job.newton {
        let (df, dr) = step(job, &p, &z, &fit);
        let mut alpha = 1.0;
        for _ in 0..6 {
            let (nf, nr) = (f + alpha * df, (rate + alpha * dr).max(0.0));
            let nr = if job.fit_rate { nr } else { rate };
            let trial = project(job, &p, &z, nf, nr);
            if trial.size < fit.size {
                (f, rate, fit) = (nf, nr, trial);
                break;
            }
            alpha *= 0.5;
        }
    }
    let (r11, r12, r22) = fit.tri;
    let fat = [fit.c[1][0] / r22, fit.c[1][1] / r22];
    let water = sub(fit.c[0], mul(r12, fat));
    let water = [water[0] / r11, water[1] / r11];
    let pair = |v: C| C32::new(v[0] as f32, v[1] as f32);
    let real = |v: f64| C32::new(v as f32, 0.0);
    let (w, a) = (size2(water).sqrt(), size2(fat).sqrt());
    let fraction = if w + a > 0.0 { a / (w + a) } else { 0.0 };
    out.copy_from_slice(&[
        pair(water),
        pair(fat),
        real(fraction),
        real(wrap(f, p.half)),
        real(rate * 1e-3),
        real(1.0),
    ]);
}

pub fn separate(
    s: &CpuSpace,
    job: &Spectral,
    table: &[f64],
    (start, y): (&[C32], &[C32]),
    out: &mut [C32],
) -> Result<()> {
    let n = s.per_item(y.len())?;
    let hw = job.h_w();
    same("series", n, job.e * hw)?;
    same("start", s.per_item(start.len())?, 2 * hw)?;
    let cost = job.e * 8 * (job.newton as usize + 1);
    s.pixels((6, hw), out, cost, |item, px, v| {
        let data = &y[item * n..][..n];
        let from = &start[item * 2 * hw..][..2 * hw];
        let guess = (f64::from(from[px].re), f64::from(from[hw + px].re));
        voxel(job, table, guess, |j| wide(data[j * hw + px]), v);
    })
}
