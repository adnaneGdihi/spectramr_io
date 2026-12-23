//! [`Lm`] on host slices; `fit_lm.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::cpu::{factor, substitute};
use super::cpu_lm_models::{R2StarB0, Vfa};
use super::jobs::{Lm, LmModel, MAX_E, MAX_LM, MAX_P};
use crate::core::error::Result;
use multiversion::multiversion;

/// Largest number of real residuals.
pub const MAX_M: usize = 2 * MAX_E;

pub type Theta = [f64; MAX_LM];
type Normal = [[f64; MAX_P]; MAX_P];

/// A model is one row: its data, its starting point, its value and Jacobian, and its maps.
pub trait Model: Sync {
    const P: usize;
    /// Real residuals.
    fn rows(&self) -> usize;
    /// The fitted reals of one voxel.
    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]);
    /// The initialiser; false when it failed and `theta` is only a fallback.
    fn start(&self, z: &[f64], aux: f64, theta: &mut Theta) -> bool;
    /// `f(theta)` of row `m` and its derivatives.
    fn row(&self, theta: &Theta, m: usize, aux: f64, jac: &mut Theta) -> f64;
    /// The maps and their variances from `theta`, its covariance and the data's scale.
    fn finish(
        &self,
        theta: &Theta,
        cov: &[[f64; MAX_P]; MAX_LM],
        scale: f64,
        maps: &mut Theta,
        var: &mut Theta,
    );
}

/// `||r||^2`, and `J^T J` (lower part) and `J^T r` when `normal` is given.
#[inline(always)]
fn assemble<M: Model>(
    model: &M,
    theta: &Theta,
    z: &[f64],
    aux: f64,
    normal: Option<(&mut Normal, &mut [f64; MAX_P])>,
) -> f64 {
    let mut rr = 0.0;
    let mut jac = [0.0; MAX_LM];
    let Some((a, g)) = normal else {
        for (m, &zm) in z.iter().enumerate() {
            rr += (model.row(theta, m, aux, &mut jac) - zm).powi(2);
        }
        return rr;
    };
    (*a, *g) = ([[0.0; MAX_P]; MAX_P], [0.0; MAX_P]);
    for (m, &zm) in z.iter().enumerate() {
        let r = model.row(theta, m, aux, &mut jac) - zm;
        rr += r * r;
        for j in 0..M::P {
            g[j] += jac[j] * r;
            for k in 0..=j {
                a[j][k] += jac[j] * jac[k];
            }
        }
    }
    rr
}

/// One voxel of `job`; `out` holds its planes, `bounds` the table's `lower, upper`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<M: Model, F: Fn(usize) -> C32>(
    job: &Lm,
    model: &M,
    bounds: &[f64],
    sample: F,
    aux: f64,
    out: &mut [C32],
) {
    let (p, maps) = (M::P, job.model.maps());
    let (lo, hi) = bounds.split_at(MAX_LM);
    let nan = C32::new(f32::NAN, f32::NAN);
    out.fill(nan);
    out[maps + 1] = C32::default();
    let mut z = [0.0; MAX_M];
    let z = &mut z[..model.rows()];
    model.data(sample, z);
    // Fitted at unit peak, so that no tolerance depends on the data's scale.
    let scale = z.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if !(scale > 0.0 && scale.is_finite() && aux.is_finite()) {
        return;
    }
    z.iter_mut().for_each(|v| *v /= scale);
    let zz: f64 = z.iter().map(|v| v * v).sum();
    let mut theta = [0.0; MAX_LM];
    let started = model.start(z, aux, &mut theta);
    let clip = |t: &mut Theta| (0..p).for_each(|j| t[j] = t[j].clamp(lo[j], hi[j]));
    clip(&mut theta);
    let (mut a, mut g) = ([[0.0; MAX_P]; MAX_P], [0.0; MAX_P]);
    let mut rr = assemble(model, &theta, z, aux, Some((&mut a, &mut g)));
    let mut converged = job.max_iter == 0 && started;
    let (mut lam, mut nu) = (1e-3, 2.0);
    for _ in 0..job.max_iter {
        let cosine = (0..p).fold(0.0f64, |m, j| m.max(g[j].abs() / (a[j][j] * rr).sqrt()));
        if rr <= 1e-24 * zz || cosine <= job.gtol {
            converged = true;
            break;
        }
        let mut b = a;
        (0..p).for_each(|j| b[j][j] += lam * a[j][j]);
        let Some(scaling) = factor(&mut b, p) else {
            (lam, nu) = (lam * nu, 2.0 * nu);
            continue;
        };
        let mut step: [f64; MAX_P] = g.map(|g| -g);
        substitute(&b, &scaling, &mut step, p);
        let mut trial = theta;
        (0..p).for_each(|j| trial[j] += step[j]);
        clip(&mut trial);
        let (mut small, mut size, mut predicted) = (0.0, 0.0, 0.0);
        for j in 0..p {
            let d = trial[j] - theta[j];
            small += a[j][j] * d * d;
            size += a[j][j] * theta[j] * theta[j];
            predicted += d * (lam * a[j][j] * d - g[j]);
        }
        if small.sqrt() <= job.xtol * (size.sqrt() + job.xtol) {
            converged = true;
            break;
        }
        let next = assemble(model, &trial, z, aux, None);
        if next < rr {
            let rho = if predicted > 0.0 {
                (rr - next) / predicted
            } else {
                0.0
            };
            lam *= (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            nu = 2.0;
            theta = trial;
            rr = assemble(model, &theta, z, aux, Some((&mut a, &mut g)));
        } else {
            (lam, nu) = (lam * nu, 2.0 * nu);
        }
    }
    let inside = (0..p).all(|j| theta[j] > lo[j] && theta[j] < hi[j]);
    let Some(scaling) = factor(&mut a, p) else {
        return;
    };
    if !(converged && inside && rr <= job.limit * zz) {
        return;
    }
    let dof = model.rows().saturating_sub(p).max(1) as f64;
    let mut cov = [[0.0; MAX_P]; MAX_LM];
    for (j, c) in cov.iter_mut().enumerate().take(p) {
        c[j] = rr / dof;
        substitute(&a, &scaling, c, p);
    }
    let (mut value, mut var) = ([0.0; MAX_LM], [0.0; MAX_LM]);
    model.finish(&theta, &cov, scale, &mut value, &mut var);
    let real = |v: f64| C32::new(v as f32, 0.0);
    for k in 0..maps {
        out[k] = real(value[k]);
        out[maps + 2 + k] = real(var[k]);
    }
    out[maps] = real(rr.sqrt() * scale);
    out[maps + 1] = real(1.0);
}

fn each<M: Model>(
    s: &CpuSpace,
    job: &Lm,
    model: &M,
    bounds: &[f64],
    (aux, y): (Option<&[f32]>, &[C32]),
    out: &mut [C32],
) -> Result<()> {
    let n = s.per_item(y.len())?;
    let hw = job.h_w;
    let work = model.rows() * M::P * M::P * (1 + job.max_iter.min(10) as usize);
    s.pixels((job.planes(), hw), out, work, |item, px, v| {
        let series = &y[item * n..][..n];
        // One transmit map may serve every item.
        let at = aux.map_or(1.0, |m| f64::from(m[(item * hw) % m.len() + px]));
        voxel(job, model, bounds, |k| series[k * hw + px], at, v);
    })
}

pub fn run(
    s: &CpuSpace,
    job: &Lm,
    table: &[f64],
    aux: Option<&[f32]>,
    y: &[C32],
    out: &mut [C32],
) -> Result<()> {
    same("series", s.per_item(y.len())?, job.e * job.h_w)?;
    same("table", table.len(), job.table_len())?;
    let (bounds, consts) = table.split_at(2 * MAX_LM);
    let data = (aux, y);
    match job.model {
        LmModel::R2StarB0 => each(s, job, &R2StarB0 { t: consts }, bounds, data, out),
        LmModel::Vfa => {
            let model = Vfa {
                tr: consts[0],
                angles: &consts[1..],
            };
            each(s, job, &model, bounds, data, out)
        }
    }
}
