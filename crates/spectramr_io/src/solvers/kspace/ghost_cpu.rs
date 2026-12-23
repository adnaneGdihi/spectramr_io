//! [`Ops`] of [`super::epi_ghost`] on host slices; `ghost.cu` holds the same arithmetic.

use super::epi_ghost::{Ghost, Ops};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::kernels::linalg::C64;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, same};
use std::f64::consts::TAU;

/// The smallest share of `S0 Sxx` that the determinant of the line fit keeps.
const DETERMINED: f64 = 1e-12;

fn wrap(v: f64) -> f64 {
    v - TAU * (v / TAU).round()
}

fn arg(z: C64) -> f64 {
    z.im.atan2(z.re)
}

fn turn(angle: f64) -> C64 {
    let (s, c) = angle.sin_cos();
    C64::new(c, s)
}

/// `z(x) = conj(P+(x)) P-(x)` of one coil's reference lines `(L, w)`; `|polarity|` is a line's weight.
fn cross(lines: &[C32], polarity: &[f64], z: &mut [C64]) {
    let w = z.len();
    for (x, z) in z.iter_mut().enumerate() {
        let mut sums = [C64::new(0.0, 0.0); 2];
        for (line, &p) in lines.chunks_exact(w).zip(polarity) {
            let v = line[x];
            sums[usize::from(p < 0.0)] += C64::new(v.re.into(), v.im.into()) * p.abs();
        }
        *z = sums[0].conj() * sums[1];
    }
}

/// The slope of `z` from its column steps, and the sum of `z` with that slope removed.
fn linear(z: &[C64]) -> (f64, C64) {
    let centre = (z.len() / 2) as f64;
    let steps: C64 = z.windows(2).map(|p| p[1] * p[0].conj()).sum();
    let slope = arg(steps);
    let rest = (z.iter().enumerate())
        .map(|(x, &z)| z * turn(-slope * (x as f64 - centre)))
        .sum();
    (slope, rest)
}

/// `[offset, slope, residual, valid]` of one coil, the offset on the branch about `common`.
fn fit(z: &[C64], common: f64) -> [f64; 4] {
    let centre = (z.len() / 2) as f64;
    let at = |x: usize| x as f64 - centre;
    let (slope, rest) = linear(z);
    let offset = arg(rest);
    let mut m = [0.0; 5];
    for (x, &v) in z.iter().enumerate() {
        let (w, x) = (v.norm(), at(x));
        let r = arg(v * turn(-(offset + slope * x)));
        for (m, t) in m.iter_mut().zip([w, w * x, w * x * x, w * r, w * x * r]) {
            *m += t;
        }
    }
    let [s0, sx, sxx, sr, sxr] = m;
    let det = s0 * sxx - sx * sx;
    if !(det > DETERMINED * s0 * sxx && det.is_finite()) {
        return [f64::NAN, f64::NAN, f64::NAN, 0.0];
    }
    let offset = offset + (sxx * sr - sx * sxr) / det;
    let slope = slope + (s0 * sxr - sx * sr) / det;
    let squares: f64 = (z.iter().enumerate())
        .map(|(x, &v)| {
            let r = arg(v * turn(-(offset + slope * at(x))));
            v.norm() * r * r
        })
        .sum();
    let offset = common + wrap(offset - common);
    [offset, slope, (squares / s0).sqrt(), 1.0]
}

impl Ops for CpuSpace<'_> {
    fn ghost_reference(&self, job: &Ghost, x: &CpuVector, out: &mut CpuVector) -> Result<()> {
        let n = job.reference();
        let (x, out) = (x.get(), out.get_mut()?);
        same("reference", x.len(), job.lead * n)?;
        same("reference copies", out.len(), self.items() * n)?;
        for (item, o) in out.chunks_exact_mut(n).enumerate() {
            o.copy_from_slice(&x[item % job.lead * n..][..n]);
        }
        Ok(())
    }

    fn ghost_fit(
        &self,
        job: &Ghost,
        table: &Self::Table,
        reference: &CpuVector,
        phasor: &mut CpuVector,
        maps: &mut [CpuVector],
    ) -> Result<()> {
        let (w, fits, coil) = (job.w, job.fits(), job.lines * job.w);
        let ref_pol = &table[2 * job.h..];
        let reference = reference.get();
        same("reference", reference.len(), self.items() * job.reference())?;
        let phasor = phasor.get_mut()?;
        same("phasor", phasor.len(), self.items() * fits * w)?;
        // One offset of all segments and coils of an item, each without its slope, is the branch
        // every fit of that item is taken on.
        let mut z = vec![C64::new(0.0, 0.0); w];
        let common: Vec<f64> = (reference.chunks_exact(job.fits() * coil))
            .map(|item| {
                let rest = item.chunks_exact(coil).map(|lines| {
                    cross(lines, ref_pol, &mut z);
                    linear(&z).1
                });
                arg(rest.sum())
            })
            .collect();
        let mut found = vec![[0.0f64; 4]; self.items() * fits];
        let t = threads_for(16 * std::mem::size_of_val(phasor), self.threads());
        let mut rows: Vec<_> = phasor.chunks_exact_mut(w).zip(&mut found).collect();
        try_for_each_run(&mut rows, 1, t, |first, run| {
            let mut z = vec![C64::new(0.0, 0.0); w];
            for (k, (phasor, found)) in run.iter_mut().enumerate() {
                let n = first + k;
                cross(&reference[n * coil..][..coil], ref_pol, &mut z);
                **found = fit(&z, common[n / job.fits()]);
                let [offset, slope, _, valid] = **found;
                for (x, p) in phasor.iter_mut().enumerate() {
                    let half = 0.5 * (offset + slope * (x as f64 - (w / 2) as f64));
                    let v = if valid > 0.0 { turn(half) } else { turn(0.0) };
                    *p = C32::new(v.re as f32, v.im as f32);
                }
            }
            Ok::<_, Error>(())
        })?;
        for (j, map) in maps.iter_mut().enumerate() {
            let map = map.get_mut()?;
            same("ghost maps", map.len(), found.len())?;
            for (o, f) in map.iter_mut().zip(&found) {
                *o = C32::new(f[j] as f32, 0.0);
            }
        }
        Ok(())
    }

    fn ghost_apply(
        &self,
        job: &Ghost,
        table: &Self::Table,
        phasor: &CpuVector,
        y: &mut CpuVector,
    ) -> Result<()> {
        let (w, h, coils) = (job.w, job.h, job.coils);
        let (polarity, segment) = (&table[..h], &table[h..2 * h]);
        let phasor = phasor.get();
        same("phasor", phasor.len(), self.items() * job.fits() * w)?;
        let y = y.get_mut()?;
        same("coil data", y.len(), self.items() * coils * h * w)?;
        let t = threads_for(2 * std::mem::size_of_val(y), self.threads());
        try_for_each_run(y, w, t, |first, run| {
            for (k, line) in run.chunks_mut(w).enumerate() {
                let at = first + k;
                let (item, coil, row) = (at / h / coils, at / h % coils, at % h);
                let fit = (item * job.segments + segment[row] as usize) * coils + coil;
                let p = &phasor[fit * w..][..w];
                if polarity[row] > 0.0 {
                    line.iter_mut().zip(p).for_each(|(v, p)| *v *= p);
                } else {
                    line.iter_mut().zip(p).for_each(|(v, p)| *v *= p.conj());
                }
            }
            Ok::<_, Error>(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_recovers_a_phase_that_wraps() {
        let (a, b) = (1.2, -0.4);
        let z: Vec<C64> = (0..48)
            .map(|x| turn(a + b * (x as f64 - 24.0)) * (1.0 + f64::from(x % 7)))
            .collect();
        let [offset, slope, residual, valid] = fit(&z, a);
        assert_eq!(valid, 1.0);
        assert!((offset - a).abs() < 1e-12 && (slope - b).abs() < 1e-12);
        assert!(residual < 1e-12);
    }
}
