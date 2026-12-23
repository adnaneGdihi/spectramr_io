//! [`Lm`] on host slices; `fit_lm.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, same};
use super::cpu::{PIVOT, factor, substitute};
use super::cpu_lm_models::{R2StarB0, Vfa};
use super::cpu_lm_perfusion::{Gamma, Ivim, Tofts};
use super::jobs::{Lm, LmModel, MAX_ALIAS, MAX_E, MAX_LM, MAX_P, reason};
use crate::core::error::Result;
use multiversion::multiversion;

/// Largest number of real residuals.
pub const MAX_M: usize = 2 * MAX_E;

pub type Theta = [f64; MAX_LM];
pub type Carry = [f64; 2];
type Normal = [[f64; MAX_P]; MAX_P];

/// A model is one row: its data, its starting point, its value and Jacobian, and its maps.
pub trait Model: Copy + Sync {
    const P: usize;
    /// Residuals of one sample, at most 2.
    const R: usize;
    /// Fit the data divided by their largest magnitude; false where the bounds are absolute.
    const NORMALISE: bool = true;
    /// Real residuals.
    fn rows(&self) -> usize;
    /// The fitted reals of one voxel.
    fn data<F: Fn(usize) -> C32>(&self, sample: F, z: &mut [f64]);
    /// Keeps what depends on the voxel and no iteration changes.
    fn at_voxel(&mut self, _aux: f64) {}
    /// The initialiser, which may keep other starts for [`Model::alias`]; false when it failed and
    /// `theta` is only a fallback.
    fn start(&mut self, z: &[f64], theta: &mut Theta) -> bool;
    /// `f(theta)` of the `R` rows of sample `k` and their derivatives. Samples are asked for in
    /// order from `k = 0`, so that a convolution can keep its sums in `carry`.
    fn sample(&self, theta: &Theta, k: usize, carry: &mut Carry, jac: &mut [Theta; 2]) -> [f64; 2];
    /// Bounds that depend on the voxel.
    fn bounds(&self, _lo: &mut Theta) {}
    /// Other minima the data cannot tell from `theta` at a glance.
    fn aliases(&self) -> usize {
        0
    }
    /// The start of alias `i`.
    fn alias(&self, _z: &[f64], _i: usize) -> Theta {
        [0.0; MAX_LM]
    }
    /// Whether two fits are the same minimum.
    fn same(&self, _a: &Theta, _b: &Theta) -> bool {
        true
    }
    /// The representative of `theta` among its exact equivalents.
    fn canonical(&self, _theta: &mut Theta) {}
    /// The maps from `theta` and the data's scale.
    fn maps(&self, theta: &Theta, scale: f64, maps: &mut Theta);
    /// The variances of the maps from the covariance of `theta`.
    fn variances(&self, theta: &Theta, cov: &[[f64; MAX_P]; MAX_LM], scale: f64, var: &mut Theta);
}

/// `||r||^2`, with `J^T J` (lower part) and `J^T r`.
#[inline(always)]
fn assemble<M: Model>(
    model: &M,
    theta: &Theta,
    z: &[f64],
    (a, g): (&mut Normal, &mut [f64; MAX_P]),
) -> f64 {
    let mut rr = 0.0;
    let mut jac = [[0.0; MAX_LM]; 2];
    let mut carry = Carry::default();
    (*a, *g) = ([[0.0; MAX_P]; MAX_P], [0.0; MAX_P]);
    for (k, zk) in z.chunks(M::R).enumerate() {
        let value = model.sample(theta, k, &mut carry, &mut jac);
        for ((&zm, f), jac) in zk.iter().zip(value).zip(&jac) {
            let r = f - zm;
            rr += r * r;
            for j in 0..M::P {
                g[j] += jac[j] * r;
                for k in 0..=j {
                    a[j][k] += jac[j] * jac[k];
                }
            }
        }
    }
    rr
}

/// One minimum reached from one start.
#[derive(Clone, Copy)]
struct Found {
    theta: Theta,
    rr: f64,
    a: Normal,
    converged: bool,
    iterations: u32,
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn descend<M: Model>(
    job: &Lm,
    model: &M,
    (lo, hi): (&Theta, &[f64]),
    (z, zz): (&[f64], f64),
    start: Theta,
    started: bool,
) -> Found {
    let p = M::P;
    let clip = |t: &mut Theta| (0..p).for_each(|j| t[j] = t[j].clamp(lo[j], hi[j]));
    let mut theta = start;
    clip(&mut theta);
    let (mut a, mut g) = ([[0.0; MAX_P]; MAX_P], [0.0; MAX_P]);
    let mut rr = assemble(model, &theta, z, (&mut a, &mut g));
    let mut converged = job.max_iter == 0 && started;
    let (mut lam, mut nu) = (1e-3, 2.0);
    let mut iterations = 0;
    while iterations < job.max_iter {
        let cosine = (0..p).fold(0.0f64, |m, j| m.max(g[j].abs() / (a[j][j] * rr).sqrt()));
        if rr <= 1e-24 * zz || cosine <= job.gtol {
            converged = true;
            break;
        }
        iterations += 1;
        let mut b = a;
        (0..p).for_each(|j| b[j][j] += lam * a[j][j]);
        let Some(scaling) = factor(&mut b, p, PIVOT) else {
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
        // The trial's normal equations are kept if it is accepted.
        let (mut at, mut gt) = (a, g);
        let next = assemble(model, &trial, z, (&mut at, &mut gt));
        if next < rr {
            let rho = if predicted > 0.0 {
                (rr - next) / predicted
            } else {
                0.0
            };
            lam *= (1.0 - (2.0 * rho - 1.0).powi(3)).max(1.0 / 3.0);
            nu = 2.0;
            theta = trial;
            (rr, a, g) = (next, at, gt);
        } else {
            (lam, nu) = (lam * nu, 2.0 * nu);
        }
    }
    Found {
        theta,
        rr,
        a,
        converged,
        iterations,
    }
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
    let real = |v: f64| C32::new(v as f32, 0.0);
    out.fill(C32::new(f32::NAN, f32::NAN));
    let fail = |out: &mut [C32], why: f64, iterations: u32| {
        out[maps + 1] = C32::default();
        out[maps + 2] = C32::new(why as f32, 0.0);
        out[maps + 3] = C32::new(iterations as f32, 0.0);
    };
    let (mut peak, mut least) = (0.0f64, f64::INFINITY);
    for e in 0..job.e {
        let v = sample(e);
        let size = f64::from(v.re).hypot(f64::from(v.im));
        (peak, least) = (peak.max(size), least.min(size));
    }
    let mut z = [0.0; MAX_M];
    let z = &mut z[..model.rows()];
    model.data(sample, z);
    // Fitted at unit peak, so that no tolerance depends on the data's scale.
    let scale = z.iter().fold(0.0f64, |a, v| a.max(v.abs()));
    if !(least > job.floor * peak && scale > 0.0 && scale.is_finite() && aux.is_finite()) {
        return fail(out, reason::NO_SIGNAL, 0);
    }
    let scale = if M::NORMALISE { scale } else { 1.0 };
    z.iter_mut().for_each(|v| *v /= scale);
    let zz: f64 = z.iter().map(|v| v * v).sum();
    let mut lo: Theta = std::array::from_fn(|j| bounds[j]);
    let mut model = *model;
    model.at_voxel(aux);
    model.bounds(&mut lo);
    let hi = &bounds[MAX_LM..];
    let mut theta = [0.0; MAX_LM];
    let started = model.start(z, &mut theta);
    let run = |theta, started| descend(job, &model, (&lo, hi), (z, zz), theta, started);
    let first = run(theta, started);
    let mut found = [first; 1 + MAX_ALIAS];
    let n = 1 + model.aliases().min(MAX_ALIAS);
    let mut best = 0;
    for i in 1..n {
        found[i] = run(model.alias(z, i - 1), started);
        if found[i].rr < found[best].rr {
            best = i;
        }
    }
    let Found {
        mut theta,
        rr,
        mut a,
        converged,
        iterations,
    } = found[best];
    let dof = model.rows().saturating_sub(p);
    // A second minimum within three standard errors of the best cannot be told from it.
    let within = rr + (9.0 * rr / dof.max(1) as f64).max(1e-12 * zz);
    let ambiguous = found[..n]
        .iter()
        .any(|f| !model.same(&f.theta, &theta) && f.rr <= within);
    let inside = (0..p).all(|j| theta[j] > lo[j] && theta[j] < hi[j]);
    let factored = factor(&mut a, p, PIVOT);
    // A voxel on a bound rarely meets a stopping rule, so the bound is what it reports.
    if !inside {
        return fail(out, reason::BOUND, iterations);
    }
    if !converged {
        let why = match job.max_iter {
            0 => reason::POOR_FIT,
            _ => reason::MAX_ITER,
        };
        return fail(out, why, iterations);
    }
    let Some(scaling) = factored else {
        return fail(out, reason::POOR_FIT, iterations);
    };
    if rr.is_nan() || rr > job.limit * zz {
        return fail(out, reason::POOR_FIT, iterations);
    }
    if ambiguous {
        return fail(out, reason::ALIAS, iterations);
    }
    model.canonical(&mut theta);
    let mut value = [0.0; MAX_LM];
    model.maps(&theta, scale, &mut value);
    for k in 0..maps {
        out[k] = real(value[k]);
    }
    out[maps] = real(rr.sqrt() * scale);
    out[maps + 1] = real(1.0);
    out[maps + 2] = real(0.0);
    out[maps + 3] = real(f64::from(iterations));
    if !job.variance {
        return;
    }
    // Without a degree of freedom the noise is unknown.
    let noise = if dof == 0 { f64::NAN } else { rr / dof as f64 };
    let mut cov = [[0.0; MAX_P]; MAX_LM];
    for (j, c) in cov.iter_mut().enumerate().take(p) {
        c[j] = 1.0;
        substitute(&a, &scaling, c, p);
        c.iter_mut().for_each(|c| *c *= noise);
    }
    let mut var = [0.0; MAX_LM];
    model.variances(&theta, &cov, scale, &mut var);
    for k in 0..maps {
        out[maps + 4 + k] = real(var[k]);
    }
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
    let work = work * (1 + model.aliases());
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
        LmModel::R2StarB0 => {
            let (t, rest) = consts.split_at(job.e);
            let model = R2StarB0 {
                t,
                period: rest[0],
                shifts: &rest[2..2 + rest[1] as usize],
            };
            each(s, job, &model, bounds, data, out)
        }
        LmModel::Vfa => {
            let model = Vfa::new(consts[0], &consts[1..]);
            each(s, job, &model, bounds, data, out)
        }
        LmModel::Ivim => {
            let model = Ivim::new(consts);
            each(s, job, &model, bounds, data, out)
        }
        LmModel::Tofts => each(s, job, &Tofts::<true>::new(consts), bounds, data, out),
        LmModel::ToftsNoVp => each(s, job, &Tofts::<false>::new(consts), bounds, data, out),
        LmModel::Gamma => each(s, job, &Gamma::new(consts, job.e), bounds, data, out),
    }
}
