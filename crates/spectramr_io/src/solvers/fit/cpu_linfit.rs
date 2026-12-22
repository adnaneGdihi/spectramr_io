//! [`Linfit`] on host slices; `fit.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::CpuSpace;
use super::jobs::{Linfit, MAX_P, Rule};
use crate::core::error::Result;
use multiversion::multiversion;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);

/// Solves the equilibrated `p x p` system for two right-hand sides; false on a small pivot.
#[inline(always)]
fn solve(n: &mut [[f64; MAX_P]; MAX_P], b: &mut [[f64; MAX_P]; 2], p: usize) -> bool {
    let mut d = [0.0; MAX_P];
    for j in 0..p {
        if n[j][j] <= 0.0 || !n[j][j].is_finite() {
            return false;
        }
        d[j] = 1.0 / n[j][j].sqrt();
    }
    for j in 0..p {
        for k in 0..=j {
            n[j][k] *= d[j] * d[k];
        }
    }
    for j in 0..p {
        for k in 0..=j {
            let mut v = n[j][k];
            for l in 0..k {
                v -= n[j][l] * n[k][l];
            }
            if j == k {
                if v.is_nan() || v <= 1e-10 {
                    return false;
                }
                n[j][j] = v.sqrt();
            } else {
                n[j][k] = v / n[k][k];
            }
        }
    }
    for b in b {
        for j in 0..p {
            b[j] *= d[j];
        }
        for j in 0..p {
            for l in 0..j {
                b[j] -= n[j][l] * b[l];
            }
            b[j] /= n[j][j];
        }
        for j in (0..p).rev() {
            for l in j + 1..p {
                b[j] -= n[l][j] * b[l];
            }
            b[j] /= n[j][j];
        }
        for j in 0..p {
            b[j] *= d[j];
        }
    }
    true
}

/// One voxel: `sample(e)` is its value at echo `e`, `out` the planes of its rule.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize) -> C32>(job: &Linfit, x: &[f64], sample: F, out: &mut [C32]) {
    let (e, p) = (job.e, job.p);
    let log = job.rule != Rule::Coefficients;
    let abs = |k| {
        let v = sample(k);
        f64::from(v.re).hypot(f64::from(v.im))
    };
    out.fill(NAN);
    let valid = out.len() - 1;
    out[valid] = C32::default();
    let peak = (0..e).map(abs).fold(0.0, f64::max);
    if log && peak <= 0.0 {
        return;
    }
    let eps = job.eps_abs + job.eps_rel * peak;
    let z = |k| {
        if log {
            [abs(k).max(eps).ln(), 0.0]
        } else {
            let v = sample(k);
            [f64::from(v.re), f64::from(v.im)]
        }
    };
    let row = |k: usize| &x[k * p..(k + 1) * p];
    let fitted = |k: usize, c: &[f64; MAX_P]| row(k).iter().zip(c).map(|(x, c)| x * c).sum::<f64>();
    // A floored echo of a decay carries no rate.
    let weight = |k: usize, fit: Option<&[f64; MAX_P]>| {
        if job.rule == Rule::T2 && abs(k) <= eps {
            return 0.0;
        }
        if job.floor > 0.0 && abs(k) < 3.0 * job.floor {
            return 0.0;
        }
        if !job.signal_weights {
            return 1.0;
        }
        match fit {
            None => (abs(k) / peak).powi(2),
            Some(c) => (2.0 * fitted(k, c)).exp() / (peak * peak),
        }
    };
    let mut c = [[0.0; MAX_P]; 2];
    // The coefficients the weights of the last solve came from.
    let mut last = [0.0; MAX_P];
    for pass in 0..=job.reweight {
        last = c[0];
        let from = (pass > 0).then_some(&last);
        let mut n = [[0.0; MAX_P]; MAX_P];
        let mut b = [[0.0; MAX_P]; 2];
        let mut used = 0;
        for k in 0..e {
            let (w, zk, xk) = (weight(k, from), z(k), row(k));
            used += usize::from(w > 0.0);
            for j in 0..p {
                for l in 0..=j {
                    n[j][l] += w * xk[j] * xk[l];
                }
                b[0][j] += w * xk[j] * zk[0];
                b[1][j] += w * xk[j] * zk[1];
            }
        }
        if used < p || !solve(&mut n, &mut b, p) {
            return;
        }
        c = b;
    }
    // The residual under the weights of the last solve.
    let mut r2 = 0.0;
    for k in 0..e {
        let w = weight(k, (job.reweight > 0).then_some(&last));
        let zk = z(k);
        r2 += w * ((zk[0] - fitted(k, &c[0])).powi(2) + (zk[1] - fitted(k, &c[1])).powi(2));
    }
    let real = |v: f64| C32::new(v as f32, 0.0);
    let residual = real(r2.sqrt() * if job.signal_weights { peak } else { 1.0 });
    match job.rule {
        Rule::Coefficients => {
            for j in 0..p {
                out[j] = C32::new(c[0][j] as f32, c[1][j] as f32);
            }
            out[p] = residual;
        }
        Rule::T2 => {
            let rate = c[0][1];
            // The fitted log drop over the echoes must exceed rounding.
            let t = (0..e).map(|k| row(k)[1]);
            let span = t.clone().fold(f64::MIN, f64::max) - t.fold(f64::MAX, f64::min);
            if rate.is_nan() || rate * span <= 1e-6 {
                return;
            }
            out[..4].copy_from_slice(&[
                real(1.0 / rate),
                real(rate),
                real(c[0][0].exp()),
                residual,
            ]);
        }
        Rule::Adc => {
            let [log_s0, rate] = [c[0][0], c[0][1]];
            out[..4].copy_from_slice(&[real(rate), real(log_s0.exp()), real(log_s0), residual]);
        }
    }
    let floored = job.rule == Rule::Adc && (0..e).any(|k| abs(k) <= eps);
    out[valid] = real(f64::from(u8::from(!floored)));
}

pub fn run(s: &CpuSpace, job: &Linfit, x: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    super::super::space_cpu::same("series", n, job.e * job.h_w)?;
    super::super::space_cpu::same("design", x.len(), job.e * job.p)?;
    let work = job.e * job.p * job.p * (1 + job.reweight as usize);
    s.pixels((job.planes(), job.h_w), out, work, |item, px, v| {
        let series = &y[item * n..][..n];
        voxel(job, x, |k| series[k * job.h_w + px], v);
    })
}
