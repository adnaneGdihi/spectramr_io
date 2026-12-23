//! [`Linfit`] on host slices; `fit.cu` holds the same arithmetic.

use super::super::space::C32;
use super::super::space_cpu::CpuSpace;
use super::cpu::{PIVOT, factor, substitute};
use super::jobs::{Linfit, MAX_P, Rule};
use crate::core::error::Result;
use crate::kernels::math::powpos::{exp_f64, ln_f64};
use multiversion::multiversion;

const NAN: C32 = C32::new(f32::NAN, f32::NAN);

/// Echoes whose scratch rows live on the stack: a short series must not clear the room of a long one.
const FEW: usize = 8;
const MORE: usize = 64;

/// The design by echo, padded to `MAX_P`, and by coefficient.
struct Design {
    rows: Vec<[f64; MAX_P]>,
    columns: Vec<f64>,
}

impl Design {
    fn new(x: &[f64], p: usize) -> Self {
        let rows = |r: &[f64]| std::array::from_fn(|j| r.get(j).copied().unwrap_or(0.0));
        Self {
            rows: x.chunks_exact(p).map(rows).collect(),
            columns: (0..p)
                .flat_map(|j| x.iter().skip(j).step_by(p).copied())
                .collect(),
        }
    }

    /// The fitted value of every echo.
    #[inline(always)]
    fn fitted(&self, c: &[f64; MAX_P], out: &mut [f64]) {
        out.fill(0.0);
        for (column, c) in self.columns.chunks_exact(out.len()).zip(c) {
            for (o, x) in out.iter_mut().zip(column) {
                *o += x * c;
            }
        }
    }
}

/// `ln` of every value in place, of positive normal numbers only when `plain`.
#[inline(always)]
fn ln(v: &mut [f64], plain: bool) {
    if plain {
        v.iter_mut().for_each(|v| *v = ln_f64(*v));
    } else {
        v.iter_mut().for_each(|v| *v = v.ln());
    }
}

/// `exp(2 v) / scale` of every value.
#[inline(always)]
fn exp_twice(v: &[f64], scale: f64, out: &mut [f64]) {
    let inside = v.iter().fold(true, |ok, v| ok & ((2.0 * v).abs() < 700.0));
    if inside {
        (out.iter_mut().zip(v)).for_each(|(o, v)| *o = exp_f64(2.0 * v) / scale);
    } else {
        (out.iter_mut().zip(v)).for_each(|(o, v)| *o = (2.0 * v).exp() / scale);
    }
}

/// One voxel: `sample(e)` is its value at echo `e`, `out` the planes of its rule.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn voxel<F: Fn(usize) -> C32>(job: &Linfit, x: &Design, sample: F, out: &mut [C32]) {
    let (e, p) = (job.e, job.p);
    let log = job.rule != Rule::Coefficients;
    out.fill(NAN);
    let valid = out.len() - 1;
    out[valid] = C32::default();
    let (mut few, mut more, mut many);
    let room = if e <= FEW {
        few = [0.0; 6 * FEW];
        &mut few[..6 * e]
    } else if e <= MORE {
        more = [0.0; 6 * MORE];
        &mut more[..6 * e]
    } else {
        many = vec![0.0; 6 * e];
        &mut many[..]
    };
    let mut rows = room.chunks_exact_mut(e);
    let [
        Some(abs),
        Some(re),
        Some(im),
        Some(w),
        Some(fit),
        Some(fit_im),
    ] = std::array::from_fn(|_| rows.next())
    else {
        return;
    };
    for k in 0..e {
        let v = sample(k);
        (re[k], im[k]) = (f64::from(v.re), f64::from(v.im));
    }
    for k in 0..e {
        abs[k] = (re[k] * re[k] + im[k] * im[k]).sqrt();
    }
    let peak = abs.iter().copied().fold(0.0, f64::max);
    if log && peak <= 0.0 {
        return;
    }
    let eps = job.eps_abs + job.eps_rel * peak;
    if log {
        (re.iter_mut().zip(&*abs)).for_each(|(z, a)| *z = a.max(eps));
        ln(re, peak.is_finite() && eps >= f64::MIN_POSITIVE);
        im.fill(0.0);
    }
    let mut c = [[0.0; MAX_P]; 2];
    for pass in 0..=job.reweight {
        if !job.signal_weights {
            w.fill(1.0);
        } else if pass == 0 {
            (w.iter_mut().zip(&*abs)).for_each(|(w, a)| *w = (a / peak).powi(2));
        } else {
            x.fitted(&c[0], fit);
            exp_twice(fit, peak * peak, w);
        }
        for (w, &a) in w.iter_mut().zip(&*abs) {
            // A floored echo of a decay carries no rate.
            if (job.rule == Rule::T2 && a <= eps) || (job.floor > 0.0 && a < 3.0 * job.floor) {
                *w = 0.0;
            }
        }
        let mut n = [[0.0; MAX_P]; MAX_P];
        let mut b = [[0.0; MAX_P]; 2];
        let mut used = 0;
        for k in 0..e {
            let xk = &x.rows[k];
            used += usize::from(w[k] > 0.0);
            // The solve reads the lower part; whole rows keep the loop free of branches.
            for j in 0..p {
                let wx = w[k] * xk[j];
                for l in 0..MAX_P {
                    n[j][l] += wx * xk[l];
                }
                b[0][j] += wx * re[k];
                b[1][j] += wx * im[k];
            }
        }
        let Some(d) = (used >= p).then(|| factor(&mut n, p, PIVOT)).flatten() else {
            return;
        };
        b.iter_mut().for_each(|b| substitute(&n, &d, b, p));
        c = b;
    }
    // The residual under the weights of the last solve.
    x.fitted(&c[0], fit);
    x.fitted(&c[1], fit_im);
    let mut r2 = 0.0;
    for k in 0..e {
        r2 += w[k] * ((re[k] - fit[k]).powi(2) + (im[k] - fit_im[k]).powi(2));
    }
    let real = |v: f64| C32::new(v as f32, 0.0);
    let residual = real(r2.sqrt() * if job.signal_weights { peak } else { 1.0 });
    match job.rule {
        Rule::Coefficients | Rule::LogCoefficients => {
            for j in 0..p {
                out[j] = C32::new(c[0][j] as f32, c[1][j] as f32);
            }
            out[p] = residual;
        }
        Rule::T2 => {
            let rate = c[0][1];
            // The fitted log drop over the echoes must exceed rounding.
            let t = x.columns[e..2 * e].iter().copied();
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
    let floored =
        matches!(job.rule, Rule::Adc | Rule::LogCoefficients) && abs.iter().any(|&a| a <= eps);
    out[valid] = real(f64::from(u8::from(!floored)));
}

pub fn run(s: &CpuSpace, job: &Linfit, x: &[f64], y: &[C32], out: &mut [C32]) -> Result<()> {
    let n = s.per_item(y.len())?;
    super::super::space_cpu::same("series", n, job.e * job.h_w)?;
    super::super::space_cpu::same("design", x.len(), job.e * job.p)?;
    let x = &Design::new(x, job.p);
    let work = job.e * job.p * job.p * (1 + job.reweight as usize);
    s.pixels((job.planes(), job.h_w), out, work, |item, px, v| {
        let series = &y[item * n..][..n];
        voxel(job, x, |k| series[k * job.h_w + px], v);
    })
}
