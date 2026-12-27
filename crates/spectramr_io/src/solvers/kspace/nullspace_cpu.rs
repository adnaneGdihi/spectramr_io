//! [`Ops`] of [`super::nullspace`] on host slices.

use super::calib::Calib;
use super::nullspace::Ops;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::spd::Spd;
use crate::kernels::linalg::{C64, Eigh};
use crate::solvers::lowrank::{HostMat, HostReals};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector};

/// Adds to `out[a][b]` at `centre - d` the sum of `p[(t, a), (t', b)]` over `t - t' = d`.
fn spread(c: &Calib, p: &[C64], out: &mut [C32]) {
    let (u, coils) = (c.unknowns(), c.coils);
    let ((h, w), (wh, ww)) = (c.plane, c.window);
    for t in 0..wh * ww {
        for s in 0..wh * ww {
            let i = (h / 2 + h + s / ww - t / ww) % h;
            let j = (w / 2 + w + s % ww - t % ww) % w;
            for a in 0..coils {
                for b in 0..coils {
                    let v = p[(t * coils + a) * u + s * coils + b];
                    out[(a * coils + b) * h * w + i * w + j] += C32::new(v.re as f32, v.im as f32);
                }
            }
        }
    }
}

/// The difference kernels of one item's projector.
fn kernels(c: &Calib, gram: &[C64], rcond: f64, out: &mut [C32]) -> Result<()> {
    let u = c.unknowns();
    out.fill(C32::default());
    let (mut values, mut vectors) = (vec![0.0; u], vec![C64::default(); u * u]);
    if gram.iter().any(|z| !z.is_finite()) {
        out.fill(C32::new(f32::NAN, f32::NAN));
        return Ok(());
    }
    Eigh::new(u).run(gram, &mut values, &mut vectors)?;
    // Ascending: the null vectors come first.
    let limit = rcond * rcond * values[u - 1].max(0.0);
    let nullity = values.iter().take_while(|v| **v < limit).count();
    if nullity == 0 {
        out.fill(C32::new(f32::NAN, f32::NAN));
        return Ok(());
    }
    let mut p = vec![C64::default(); u * u];
    for (row, a) in p.chunks_mut(u).zip(vectors.chunks(u)) {
        for (v, b) in row.iter_mut().zip(vectors.chunks(u)) {
            *v = a[..nullity]
                .iter()
                .zip(&b[..nullity])
                .map(|(a, b)| a * b.conj())
                .sum();
        }
    }
    spread(c, &p, out);
    Ok(())
}

impl Ops for CpuSpace<'_> {
    fn null_scratch(&self, _: usize) -> Result<Vec<C64>> {
        Ok(Vec::new())
    }

    fn null_kernels(
        &self,
        c: &Calib,
        rcond: f64,
        gram: &Vec<C64>,
        _: &mut Vec<C64>,
        out: &mut CpuVector,
    ) -> Result<()> {
        let u = c.unknowns();
        let per = c.coils * c.coils * c.plane.0 * c.plane.1;
        let out = out.get_mut()?;
        try_for_each_run(out, per, self.threads(), |first, run| {
            for (k, o) in run.chunks_mut(per).enumerate() {
                let item = first + k;
                kernels(c, &gram[item * u * u..(item + 1) * u * u], rcond, o)?;
            }
            Ok::<_, Error>(())
        })
    }

    fn circulant_gram(
        &self,
        c: &Calib,
        scale: f64,
        corr: &CpuVector,
        add: bool,
        gram: &mut HostMat,
    ) -> Result<()> {
        let (u, coils) = (c.unknowns(), c.coils);
        let ((h, w), (wh, ww)) = (c.plane, c.window);
        let per = coils * coils * h * w;
        for (corr, gram) in (corr.get().chunks(per)).zip(gram.data.chunks_mut(u * u)) {
            for (at, g) in gram.iter_mut().enumerate() {
                let ((t, a), (s, b)) = (
                    (at / u / coils, at / u % coils),
                    (at % u / coils, at % u % coils),
                );
                debug_assert!(t < wh * ww);
                let i = (h / 2 + h + s / ww - t / ww) % h;
                let j = (w / 2 + w + s % ww - t % ww) % w;
                let v = corr[(b * coils + a) * h * w + i * w + j];
                let v = C64::new(f64::from(v.re), f64::from(v.im)) * scale;
                *g = if add { *g + v } else { v };
            }
        }
        Ok(())
    }

    fn power_gains(
        &self,
        w: &HostReals,
        top: &CpuScalars,
        e: f64,
        q: f64,
        d: &mut HostReals,
    ) -> Result<()> {
        for (item, (w, d)) in (w.data.chunks(w.len))
            .zip(d.data.chunks_mut(w.len))
            .enumerate()
        {
            let unit = e * top.at(item);
            for (w, d) in w.iter().zip(d) {
                *d = match unit == 0.0 {
                    true => 1.0,
                    false => (1.0 + w.max(0.0) / unit).powf(-q),
                };
            }
        }
        Ok(())
    }

    fn shifted_inverses(
        &self,
        _: &(),
        gram: &HostMat,
        top: &CpuScalars,
        shifts: &[(f64, f64)],
        _: (&mut HostMat, &mut HostMat),
        out: &mut HostMat,
    ) -> Result<()> {
        let n = (gram.data.len() / self.items()).isqrt();
        let threads = threads_for(16 * n * gram.data.len() * shifts.len(), self.threads());
        try_for_each_run(&mut out.data, n * n, threads, |first, run| {
            for (k, out) in run.chunks_mut(n * n).enumerate() {
                let mut one = vec![C64::default(); if shifts.len() > 1 { n * n } else { 0 }];
                for (j, &(e, weight)) in shifts.iter().enumerate() {
                    let to = if j == 0 { &mut *out } else { &mut one[..] };
                    let unit = e * top.at(first + k);
                    if unit == 0.0 {
                        to.fill(C64::default());
                        to.iter_mut().step_by(n + 1).for_each(|v| v.re = weight);
                    } else {
                        let mut a = gram.data[(first + k) * n * n..][..n * n].to_vec();
                        a.iter_mut().step_by(n + 1).for_each(|v| *v += unit);
                        match Spd::new(a, n) {
                            Some(l) => l.inverse(weight * unit, to),
                            None => to.fill(C64::new(f64::NAN, f64::NAN)),
                        }
                    }
                    if j > 0 {
                        out.iter_mut().zip(&one).for_each(|(o, v)| *o += v);
                    }
                }
            }
            Ok::<_, Error>(())
        })
    }

    fn difference_kernels(
        &self,
        c: &Calib,
        p: &HostMat,
        _: &mut CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let size = c.unknowns() * c.unknowns();
        let per = c.coils * c.coils * c.plane.0 * c.plane.1;
        try_for_each_run(out.get_mut()?, per, self.threads(), |first, run| {
            for (k, o) in run.chunks_mut(per).enumerate() {
                o.fill(C32::default());
                spread(c, &p.data[(first + k) * size..][..size], o);
            }
            Ok::<_, Error>(())
        })
    }
}
