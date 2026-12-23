//! [`Ops`] of [`super::grappa_gfactor`] on host slices, a row of pixels at a time; `gmap.cu` holds
//! the same arithmetic.

use super::grappa_gfactor::{Gmap, Ops};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, same};
use multiversion::multiversion;
use std::ops::Range;

/// `exp(-2 pi i d (k - n / 2) / n)` at every `k` of an axis of `n`, for the offsets `d` of a window
/// of `taps` samples.
fn ramps(taps: usize, n: usize) -> Vec<C32> {
    (0..taps)
        .flat_map(|t| {
            let d = t as i64 - (taps / 2) as i64;
            (0..n).map(move |k| {
                let turns = (d * (k as i64 - (n / 2) as i64)) as f64 / n as f64;
                let (s, c) = (-std::f64::consts::TAU * turns).sin_cos();
                C32::new(c as f32, s as f32)
            })
        })
        .collect()
}

/// The buffers of one row: coil `c` of pixel `x` at `c w + x`.
struct Row {
    p: Vec<C32>,
    a: Vec<C32>,
    v: Vec<C32>,
    phase: Vec<C32>,
}

/// `p Psi p^H` of pixel `x`.
fn form(v: &[C32], psi: &[C32], coils: usize, w: usize, x: usize) -> f64 {
    let at = |c: usize| {
        let z = v[c * w + x];
        C64::new(z.re.into(), z.im.into())
    };
    let mut total = 0.0;
    for a in 0..coils {
        let mut row = C64::new(0.0, 0.0);
        for b in 0..coils {
            let q = psi[a * coils + b];
            row += C64::new(q.re.into(), q.im.into()) * at(b).conj();
        }
        total += (at(a) * row).re;
    }
    total
}

/// The g-factor of row `y`, into `out`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn line(
    job: &Gmap<Vec<u32>>,
    weights: &[C32],
    psi: &[C32],
    (columns, rows): (&[C32], &[C32]),
    y: usize,
    buf: &mut Row,
    out: &mut [C32],
) {
    let (coils, (h, w)) = (job.coils, job.plane);
    let ww = job.window.1;
    let sys = job.sys;
    buf.a.copy_from_slice(&buf.p);
    for s in 0..sys.count() {
        let (from, n) = (sys.start[s] as usize, sys.size(s));
        let own = &weights[from * coils..][..coils * n];
        for (i, &column) in sys.sources[from..from + n].iter().enumerate() {
            let (tap, source) = (column as usize / coils, column as usize % coils);
            buf.v.fill(C32::default());
            for (target, p) in buf.p.chunks_exact(w).enumerate() {
                let q = own[target * n + i];
                buf.v.iter_mut().zip(p).for_each(|(v, p)| *v += p * q);
            }
            let row = rows[(tap / ww) * h + y];
            let column = &columns[(tap % ww) * w..][..w];
            (buf.phase.iter_mut().zip(column)).for_each(|(o, c)| *o = c * row);
            let a = &mut buf.a[source * w..][..w];
            (a.iter_mut().zip(&buf.v).zip(&buf.phase)).for_each(|((a, v), f)| *a += v * f);
        }
    }
    for (x, o) in out.iter_mut().enumerate() {
        let (got, full) = (
            form(&buf.a, psi, coils, w, x),
            form(&buf.p, psi, coils, w, x),
        );
        let g = if full > 0.0 && got >= 0.0 {
            (got / full).sqrt() / job.acceleration as f64
        } else {
            f64::NAN
        };
        *o = C32::new(g as f32, 0.0);
    }
}

impl Ops for CpuSpace<'_> {
    fn covariance(&self, v: &CpuVector) -> Result<Option<Vec<C64>>> {
        let wide = |z: &C32| C64::new(z.re.into(), z.im.into());
        Ok(Some(v.get().iter().map(wide).collect()))
    }

    fn psi(&self, given: Option<&CpuVector>, coils: usize, out: &mut CpuVector) -> Result<()> {
        let n = coils * coils;
        let out = out.get_mut()?;
        same("covariance copies", out.len(), self.items() * n)?;
        for o in out.chunks_exact_mut(n) {
            match given {
                Some(v) => o.copy_from_slice(v.get()),
                None => {
                    o.fill(C32::default());
                    o.iter_mut().step_by(coils + 1).for_each(|o| o.re = 1.0);
                }
            }
        }
        Ok(())
    }

    fn gmap(
        &self,
        job: &Gmap<Vec<u32>>,
        items: Range<usize>,
        weights: &CpuVector,
        sens: &CpuVector,
        psi: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (coils, (h, w)) = (job.coils, job.plane);
        let hw = h * w;
        let (weights, sens, psi) = (weights.get(), sens.get(), psi.get());
        same("sensitivities", sens.len(), job.lead * coils * hw)?;
        let per = weights.len() / self.items();
        let columns = ramps(job.window.1, w);
        let rows = ramps(job.window.0, h);
        let out = out.get_mut()?;
        same("g-factor", out.len(), self.items() * hw)?;
        let out = &mut out[items.start * hw..items.end * hw];
        let t = threads_for(64 * std::mem::size_of_val(out), self.threads());
        try_for_each_run(out, w, t, |first, run| {
            let zero = |n| vec![C32::default(); n];
            let mut buf = Row {
                p: zero(coils * w),
                a: zero(coils * w),
                v: zero(w),
                phase: zero(w),
            };
            for (k, out) in run.chunks_mut(w).enumerate() {
                let at = first + k;
                let (item, y) = (items.start + at / h, at % h);
                let own = &sens[(item % job.lead) * coils * hw..][..coils * hw];
                for (c, p) in buf.p.chunks_exact_mut(w).enumerate() {
                    let s = &own[c * hw + y * w..][..w];
                    p.iter_mut().zip(s).for_each(|(p, s)| *p = s.conj());
                }
                let weights = &weights[item * per..][..per];
                let psi = &psi[item * coils * coils..][..coils * coils];
                line(job, weights, psi, (&columns, &rows), y, &mut buf, out);
            }
            Ok::<_, Error>(())
        })
    }
}
