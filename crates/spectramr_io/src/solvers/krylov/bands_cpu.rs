//! The host half of [`Bands`].

use super::bands::{Bands, Curve, Damp, GRID};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{map_runs, threads_for, try_for_each_owned};
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector, CpuWeights};

/// `(|u|^2 + eps)` of an element of two components.
fn size(u: [C32; 2], eps: f64) -> f64 {
    let sq = |z: C32| f64::from(z.re).powi(2) + f64::from(z.im).powi(2);
    sq(u[0]) + sq(u[1]) + eps
}

impl Curve {
    fn at(self, u: [C32; 2], v: [C32; 2], eps: f64) -> [C32; 2] {
        let t = size(u, eps);
        let w = 1.0 / t.sqrt();
        let first = |x: f64| [C32::new(x as f32, 0.0), C32::default()];
        match self {
            Curve::Weight => v.map(|z| z * w as f32),
            Curve::Hessian => {
                let re = |a: C32, b: C32| {
                    f64::from(a.re) * f64::from(b.re) + f64::from(a.im) * f64::from(b.im)
                };
                let k = w * w * w * (re(u[0], v[0]) + re(u[1], v[1]));
                [0, 1].map(|c| v[c] * w as f32 - u[c] * k as f32)
            }
            Curve::Peak => first(w),
            Curve::Root => first(t.sqrt().sqrt()),
        }
    }
}

/// `f` of every element of the band, over its rows.
fn over(job: &Damp, x: &[C32], mut f: impl FnMut(usize, C32)) {
    for i in 0..job.band.size.0 {
        let at = (job.band.at.0 + i) * job.width + job.band.at.1;
        for (k, z) in x[at..][..job.band.size.1].iter().enumerate() {
            f(at + k, *z);
        }
    }
}

fn abs(z: C32) -> f64 {
    f64::from(z.re).hypot(f64::from(z.im))
}

/// The threshold of least complex SURE, without its constant `-len tau`.
fn best(job: &Damp, r: &[C32], tau: f64) -> f64 {
    let t: Vec<f64> = (0..GRID).map(|j| job.threshold(j) * tau.sqrt()).collect();
    // An element is above the first `k` thresholds: sums over it, by k.
    let (mut below, mut count, mut inverse) = ([0.0; GRID + 1], [0.0; GRID + 1], [0.0; GRID + 1]);
    over(job, r, |_, z| {
        let a = abs(z);
        let k = t.partition_point(|&t| a > t);
        below[k] += a * a;
        count[k] += 1.0;
        inverse[k] += if a > 0.0 { 1.0 / a } else { 0.0 };
    });
    let (mut least, mut at) = (f64::INFINITY, 0.0);
    for (j, &t) in t.iter().enumerate() {
        let under: f64 = below[..=j].iter().sum();
        let (n, inv): (f64, f64) = (count[j + 1..].iter().sum(), inverse[j + 1..].iter().sum());
        let cost = (t * t + 2.0 * tau) * n + under - t * tau * inv;
        if cost < least {
            (least, at) = (cost, t);
        }
    }
    at
}

fn damp(job: &Damp, r: &[C32], tau: f64, g: &mut [C32], next: &mut [C32]) -> f64 {
    let t = best(job, r, tau);
    let mut alpha = 0.0;
    over(job, r, |e, z| {
        let a = abs(z);
        g[e] = C32::default();
        if a > t {
            g[e] = z * (1.0 - t / a) as f32;
            alpha += 1.0 - t / (2.0 * a);
        }
    });
    alpha /= job.band.count() as f64;
    let mut c = 1.0 / (1.0 - alpha);
    if job.fitted {
        let (mut num, mut den) = (0.0, 0.0);
        over(job, r, |e, z| {
            let d = g[e] - z * alpha as f32;
            num += f64::from(z.re) * f64::from(d.re) + f64::from(z.im) * f64::from(d.im);
            den += f64::from(d.re).powi(2) + f64::from(d.im).powi(2);
        });
        c = num / den;
    }
    // A band with nothing above the threshold has g = r~ = 0, and one with nothing below r~ = r.
    let c = if c.is_finite() { c as f32 } else { 0.0 };
    over(job, r, |e, z| {
        next[e] = match alpha >= 1.0 {
            true => z,
            false => (g[e] - z * alpha as f32) * c,
        };
    });
    t
}

impl<'a> Bands for CpuSpace<'a> {
    fn curve(
        &self,
        kind: Curve,
        eps: &CpuScalars,
        u: &CpuVector<'a>,
        v: &CpuVector<'a>,
        out: &mut CpuVector<'a>,
    ) -> Result<()> {
        let (u, v, out) = (u.get(), v.get(), out.get_mut()?);
        let each = self.per_item(out.len())?;
        if u.len() != out.len() || v.len() != out.len() || !each.is_multiple_of(2) {
            return Err(Error::Value(format!(
                "curve: {} and {} elements for {}",
                u.len(),
                v.len(),
                out.len()
            )));
        }
        let n = each / 2;
        const RUN: usize = 4096;
        let mut parts = Vec::new();
        for (i, o) in out.chunks_exact_mut(each.max(1)).enumerate() {
            let (a, b) = o.split_at_mut(n);
            for (k, (a, b)) in a.chunks_mut(RUN).zip(b.chunks_mut(RUN)).enumerate() {
                parts.push((i, i * each + k * RUN, a, b));
            }
        }
        let threads = threads_for(3 * std::mem::size_of_val(u), self.threads());
        try_for_each_owned(parts, threads, |(i, at, a, b)| {
            let eps = eps.at(i);
            for (e, (a, b)) in (at..).zip(a.iter_mut().zip(b)) {
                [*a, *b] = kind.at([u[e], u[e + n]], [v[e], v[e + n]], eps);
            }
            Ok(())
        })
    }

    fn spread(
        &self,
        spectra: &CpuWeights<'a>,
        (a, c, items): (&CpuWeights<'a>, &CpuWeights<'a>, usize),
        z: &CpuVector<'a>,
        tau: &mut Vec<f64>,
    ) -> Result<()> {
        let (spectra, a, c, z) = (spectra.get(), a.get(), c.get(), z.get());
        let n = self.per_item(z.len())?;
        let bands = spectra.len() / n.max(1);
        let jobs: Vec<(usize, usize)> = (0..tau.len()).map(|k| (k / bands, k % bands)).collect();
        let threads = threads_for(16 * jobs.len() * n, self.threads());
        let sums = map_runs(&jobs, threads, |run| {
            (run.iter())
                .map(|&(i, b)| {
                    let own = if items == 1 { 0 } else { i * n };
                    let mut sum = 0.0;
                    for (k, z) in z[i * n..][..n].iter().enumerate() {
                        let size = f64::from(z.re).powi(2) + f64::from(z.im).powi(2);
                        sum += f64::from(spectra[b * n + k])
                            * (f64::from(a[own + k]) * size + f64::from(c[own + k]));
                    }
                    sum
                })
                .collect::<Vec<f64>>()
        });
        for (t, v) in tau.iter_mut().zip(sums.into_iter().flatten()) {
            *t = v;
        }
        Ok(())
    }

    fn damp(
        &self,
        job: &Damp,
        (r, tau): (&CpuVector<'a>, &Vec<f64>),
        thresholds: &mut Vec<f64>,
        _: &mut Vec<f64>,
        (g, next): (&mut CpuVector<'a>, &mut CpuVector<'a>),
    ) -> Result<()> {
        let (r, g, next) = (r.get(), g.get_mut()?, next.get_mut()?);
        let n = self.per_item(r.len())?.max(1);
        let (b, bands) = job.index;
        let parts: Vec<_> = (r.chunks(n).zip(tau.chunks(bands)))
            .zip(g.chunks_mut(n).zip(next.chunks_mut(n)))
            .zip(thresholds.chunks_mut(bands))
            .collect();
        let threads = threads_for(64 * parts.len() * job.band.count(), self.threads());
        try_for_each_owned(parts, threads, |(((r, tau), (g, next)), t)| {
            t[b] = damp(job, r, tau[b], g, next);
            Ok(())
        })
    }
}
