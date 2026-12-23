//! [`Ops`] of [`super::nullspace`] on host slices.

use super::calib::Calib;
use super::nullspace::Ops;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::try_for_each_run;
use crate::kernels::linalg::{C64, Eigh};
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

/// The difference kernels of one item's projector.
fn kernels(c: &Calib, gram: &[C64], rcond: f64, out: &mut [C32]) -> Result<()> {
    let (u, coils) = (c.unknowns(), c.coils);
    let ((h, w), (wh, ww)) = (c.plane, c.window);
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
    Ok(())
}

impl Ops for CpuSpace<'_> {
    fn mirror_gram(&self, c: &Calib, gram: &mut Vec<C64>) -> Result<()> {
        let (u, coils) = (c.unknowns(), c.coils);
        let other = |a: usize| a - a % coils + (a % coils + coils / 2) % coils;
        for m in gram.chunks_mut(u * u) {
            for a in (0..u).filter(|a| a % coils < coils / 2) {
                for b in 0..u {
                    let at = other(a) * u + other(b);
                    let v = m[a * u + b] + m[at].conj();
                    (m[a * u + b], m[at]) = (v, v.conj());
                }
            }
        }
        Ok(())
    }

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
}
