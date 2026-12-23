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

/// `[offset, slope, residual, valid]` of one coil, from the peak of the centred spectrum of `z` in
/// `bins` and one weighted least-squares step.
fn fit(z: &[C64], bins: &[C32]) -> [f64; 4] {
    let centre = (z.len() / 2) as f64;
    let at = |x: usize| x as f64 - centre;
    let power = |v: &C32| f64::from(v.re).powi(2) + f64::from(v.im).powi(2);
    // The first of the largest bins.
    let mut peak = 0;
    for (k, v) in bins.iter().enumerate() {
        if power(v) > power(&bins[peak]) {
            peak = k;
        }
    }
    let slope = TAU * (peak as f64 - (bins.len() / 2) as f64) / bins.len() as f64;
    let offset = arg(C64::new(bins[peak].re.into(), bins[peak].im.into()));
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
    [wrap(offset), slope, (squares / s0).sqrt(), 1.0]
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

    fn ghost_cross(
        &self,
        job: &Ghost,
        table: &Self::Table,
        reference: &CpuVector,
        z: &mut CpuVector,
    ) -> Result<()> {
        let (w, n, coil) = (job.w, job.padded(), job.lines * job.w);
        let ref_pol = &table[2 * job.h..];
        let reference = reference.get();
        same("reference", reference.len(), self.items() * job.reference())?;
        let out = z.get_mut()?;
        same("padded z", out.len(), self.items() * job.fits() * n)?;
        let t = threads_for(2 * std::mem::size_of_val(out), self.threads());
        try_for_each_run(out, n, t, |first, run| {
            let mut z = vec![C64::new(0.0, 0.0); w];
            for (k, out) in run.chunks_mut(n).enumerate() {
                cross(&reference[(first + k) * coil..][..coil], ref_pol, &mut z);
                let peak = (z.iter())
                    .map(|v| v.re.abs().max(v.im.abs()))
                    .fold(0.0, f64::max);
                let scale = if peak > 0.0 { 1.0 / peak } else { 0.0 };
                out.fill(C32::default());
                for (o, v) in out[n / 2 - w / 2..].iter_mut().zip(&z) {
                    *o = C32::new((v.re * scale) as f32, (v.im * scale) as f32);
                }
            }
            Ok::<_, Error>(())
        })
    }

    fn ghost_fit(
        &self,
        job: &Ghost,
        table: &Self::Table,
        reference: &CpuVector,
        spectrum: &CpuVector,
        phasor: &mut CpuVector,
        maps: &mut [CpuVector],
        dead: &mut CpuVector,
    ) -> Result<()> {
        let (w, n, fits, coil) = (job.w, job.padded(), job.fits(), job.lines * job.w);
        let ref_pol = &table[2 * job.h..];
        let (reference, spectrum) = (reference.get(), spectrum.get());
        same("reference", reference.len(), self.items() * job.reference())?;
        same("spectrum", spectrum.len(), self.items() * fits * n)?;
        let phasor = phasor.get_mut()?;
        same("phasor", phasor.len(), self.items() * fits * w)?;
        let mut found = vec![[0.0f64; 4]; self.items() * fits];
        let t = threads_for(16 * std::mem::size_of_val(phasor), self.threads());
        let mut rows: Vec<_> = phasor.chunks_exact_mut(w).zip(&mut found).collect();
        try_for_each_run(&mut rows, 1, t, |first, run| {
            let mut z = vec![C64::new(0.0, 0.0); w];
            for (k, (phasor, found)) in run.iter_mut().enumerate() {
                let at = first + k;
                cross(&reference[at * coil..][..coil], ref_pol, &mut z);
                **found = fit(&z, &spectrum[at * n..][..n]);
                let [offset, slope, _, valid] = **found;
                for (x, p) in phasor.iter_mut().enumerate() {
                    let phase = offset + slope * (x as f64 - (w / 2) as f64);
                    let v = turn(if valid > 0.0 { -phase } else { 0.0 });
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
        let dead = dead.get_mut()?;
        same("dead segments", dead.len(), found.len())?;
        let segments = reference.chunks(job.coils * coil);
        for (coils, lines) in dead.chunks_mut(job.coils).zip(segments) {
            let silent = lines.iter().all(|v| v.re == 0.0 && v.im == 0.0);
            coils.fill(C32::new(f32::from(u8::from(silent)), 0.0));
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
                if polarity[row] < 0.0 {
                    line.iter_mut().zip(p).for_each(|(v, p)| *v *= p);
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
        // The centred spectrum of z in 8 times its length.
        let bins: Vec<C32> = (0..384)
            .map(|k| {
                let step = TAU * (f64::from(k) - 192.0) / 384.0;
                let sum: C64 = (z.iter().enumerate())
                    .map(|(x, &z)| z * turn(-step * (x as f64 - 24.0)))
                    .sum();
                C32::new(sum.re as f32, sum.im as f32)
            })
            .collect();
        let [offset, slope, residual, valid] = fit(&z, &bins);
        assert_eq!(valid, 1.0);
        assert!((offset - a).abs() < 1e-12 && (slope - b).abs() < 1e-12);
        assert!(residual < 1e-12);
    }
}
