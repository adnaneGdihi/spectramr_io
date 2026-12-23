//! [`Ops`] on host slices: the Gram matrix through [`gram_threads`], the ridge solves through the
//! one complex Cholesky, one system per thread.

use super::calib::{Calib, Ops, Systems, Uploaded};
use super::noise_cpu::percentile;
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::kernels::linalg::chol::cholesky_herm;
use crate::kernels::linalg::gram::gram_threads;
use crate::kernels::linalg::mix::mix_threads;
use crate::kernels::linalg::{C64, Planes, PlanesMut};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector};
use std::ops::Range;

fn output<'a>(v: &'a mut CpuVector) -> Result<&'a mut [C32]> {
    match v {
        CpuVector::Own(v) => Ok(v),
        CpuVector::Out(v) => Ok(v),
        CpuVector::In(_) => Err(Error::Runtime("a solver wrote to an input vector".into())),
    }
}

/// A pivot below this share of the largest diagonal is rank deficiency of complex64 samples, on
/// the host as on the device (`kc_ridge`).
const SINGULAR: f64 = 1e-12;

/// `(G[sources, sources] + lam ||.||_F / n I) X = G[sources, targets]`; `w` is `X^T`, `(nt, n)`.
fn ridge(g: &[C64], u: usize, (sources, targets): (&[u32], &[u32]), lam: f64, w: &mut [C32]) {
    let n = sources.len();
    let at = |i: u32, j: u32| g[i as usize * u + j as usize];
    let mut a: Vec<C64> = (sources.iter())
        .flat_map(|&i| sources.iter().map(move |&j| at(i, j)))
        .collect();
    let load = lam * a.iter().map(C64::norm_sqr).sum::<f64>().sqrt() / n as f64;
    (0..n).for_each(|i| a[i * n + i] += load);
    let floor = SINGULAR * (0..n).map(|i| a[i * n + i].re).fold(0.0, f64::max);
    let regular = |l: &Vec<C64>| (0..n).all(|i| l[i * n + i].re.powi(2) > floor);
    let Some(l) = cholesky_herm(&a, n).ok().filter(regular) else {
        w.fill(C32::new(f32::NAN, f32::NAN));
        return;
    };
    for (c, &t) in targets.iter().enumerate() {
        let mut x: Vec<C64> = sources.iter().map(|&i| at(i, t)).collect();
        for i in 0..n {
            let s: C64 = (0..i).map(|k| l[i * n + k] * x[k]).sum();
            x[i] = (x[i] - s) / l[i * n + i].re;
        }
        for i in (0..n).rev() {
            let s: C64 = (i + 1..n).map(|k| l[k * n + i].conj() * x[k]).sum();
            x[i] = (x[i] - s) / l[i * n + i].re;
        }
        for (i, v) in x.iter().enumerate() {
            w[c * n + i] = C32::new(v.re as f32, v.im as f32);
        }
    }
}

impl Ops for CpuSpace<'_> {
    type Indices = Vec<u32>;
    type Wide = Vec<C64>;

    fn indices(&self, values: &[u32]) -> Result<Vec<u32>> {
        Ok(values.to_vec())
    }

    fn wide(&self, n: usize) -> Result<Vec<C64>> {
        Ok(vec![C64::default(); self.items() * n])
    }

    fn solve_scratch(&self, _: &[Systems]) -> Result<Vec<C64>> {
        Ok(Vec::new())
    }

    fn gram_scratch(&self, _: &[Calib]) -> Result<Vec<C64>> {
        Ok(Vec::new())
    }

    fn calib_gram(
        &self,
        c: &Calib,
        items: Range<usize>,
        y: &CpuVector,
        _: &mut Vec<C64>,
        gram: &mut Vec<C64>,
    ) -> Result<()> {
        let (u, rows, hw) = (c.unknowns(), c.equations(), c.plane.0 * c.plane.1);
        let y = y.get();
        let mut a = vec![C32::default(); u * rows];
        for item in items {
            let coils = &y[item * c.coils * hw..(item + 1) * c.coils * hw];
            for (col, column) in a.chunks_mut(rows).enumerate() {
                let (t, coil) = (col / c.coils, col % c.coils);
                let plane = &coils[coil * hw + c.offset(t)..];
                (column.iter_mut().enumerate()).for_each(|(r, v)| *v = plane[c.origin(r)]);
            }
            let out = &mut gram[item * u * u..(item + 1) * u * u];
            let x = Planes::Complex(&a[..]);
            gram_threads(x, (1, u, rows), 0..rows, None, false, out, self.threads())?;
            // gram_threads returns a a^H / rows with the columns of A as its rows.
            out.iter_mut().for_each(|v| *v = v.conj() * rows as f64);
        }
        Ok(())
    }

    fn ridge_solve(
        &self,
        (sys, _): (&Systems, &Uploaded<Vec<u32>>),
        (u, lam): (usize, f64),
        items: Range<usize>,
        gram: &Vec<C64>,
        _: &mut Vec<C64>,
        weights: &mut CpuVector,
    ) -> Result<()> {
        let weights = output(weights)?;
        let per = weights.len() / self.items();
        let mut parts = Vec::new();
        let mine = &mut weights[items.start * per..items.end * per];
        for (k, mut rest) in mine.chunks_mut(per.max(1)).enumerate() {
            for s in 0..sys.count() {
                let (w, more) = rest.split_at_mut(sys.size(s) * sys.nt);
                parts.push((items.start + k, s, w));
                rest = more;
            }
        }
        let work = 16 * parts.len() * sys.largest().pow(2);
        try_for_each_owned(parts, threads_for(work, self.threads()), |(item, s, w)| {
            let range = sys.start[s] as usize..sys.start[s + 1] as usize;
            let targets = &sys.targets[s * sys.nt..(s + 1) * sys.nt];
            let g = &gram[item * u * u..(item + 1) * u * u];
            ridge(g, u, (&sys.sources[range], targets), lam, w);
            Ok(())
        })
    }

    fn apply_scratch(&self, samples: usize) -> Result<Self::Vector> {
        Ok(CpuVector::Own(vec![C32::default(); samples]))
    }

    fn interpolate(
        &self,
        (coils, hw, outs): (usize, usize, usize),
        (offsets, taps): (&Vec<u32>, usize),
        (points, count): (&Vec<u32>, usize),
        (places, place_hw): (&Vec<u32>, usize),
        (weights, at): (&CpuVector, usize),
        items: Range<usize>,
        y: &CpuVector,
        scratch: &mut CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (y, weights) = (y.get(), weights.get());
        let n = taps * coils;
        let per = weights.len() / self.items();
        let (source, result) = output(scratch)?[..(n + outs) * count].split_at_mut(n * count);
        let out = output(out)?;
        for item in items {
            let data = &y[item * coils * hw..(item + 1) * coils * hw];
            let rows: Vec<_> = source.chunks_mut(count).enumerate().collect();
            let t = threads_for(2 * n * count, self.threads());
            try_for_each_owned(rows, t, |(k, row)| {
                let plane = &data[(k % coils) * hw..(k % coils + 1) * hw];
                let offset = offsets[k / coils];
                for (v, &p) in row.iter_mut().zip(&points[..count]) {
                    *v = plane[p.wrapping_add(offset) as usize];
                }
                Ok::<(), Error>(())
            })?;
            let m = &weights[item * per + at..item * per + at + n * outs];
            let x = Planes::Complex(&*source);
            let into = PlanesMut::Complex(result);
            mix_threads(m, false, x, (1, n, count), outs, into, self.threads())?;
            let per_item = outs * place_hw;
            let planes = out[item * per_item..(item + 1) * per_item].chunks_mut(place_hw);
            for (plane, values) in planes.zip(result.chunks(count)) {
                for (&p, &v) in places[..count].iter().zip(values) {
                    plane[p as usize] = v;
                }
            }
        }
        Ok(())
    }

    fn interpolate_points(
        &self,
        (coils, hw): (usize, usize),
        (sys, _): (&Systems, &Uploaded<Vec<u32>>),
        offsets: &Vec<u32>,
        (points, pattern, count): (&Vec<u32>, &Vec<u32>, usize),
        items: Range<usize>,
        y: &CpuVector,
        weights: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (y, weights) = (y.get(), weights.get());
        let per = weights.len() / self.items();
        let out = output(out)?;
        let mut values = vec![C32::default(); coils * count];
        for item in items {
            let data = &y[item * coils * hw..(item + 1) * coils * hw];
            let rows: Vec<_> = values.chunks_mut(coils).enumerate().collect();
            let t = threads_for(sys.largest() * coils * count, self.threads());
            try_for_each_owned(rows, t, |(q, row)| {
                let (s, p) = (pattern[q] as usize, points[q]);
                let (from, n) = (sys.start[s] as usize, sys.size(s));
                let sources: Vec<C32> = (sys.sources[from..from + n].iter())
                    .map(|&c| {
                        let (tap, coil) = (c as usize / coils, c as usize % coils);
                        data[coil * hw + p.wrapping_add(offsets[tap]) as usize]
                    })
                    .collect();
                let at = item * per + from * coils;
                for (v, w) in row.iter_mut().zip(weights[at..at + n * coils].chunks(n)) {
                    *v = w.iter().zip(&sources).map(|(w, x)| w * x).sum();
                }
                Ok::<(), Error>(())
            })?;
            let planes = &mut out[item * coils * hw..(item + 1) * coils * hw];
            for (row, &p) in values.chunks(coils).zip(&points[..count]) {
                let each = planes.chunks_mut(hw).zip(row);
                each.for_each(|(plane, v)| plane[p as usize] = *v);
            }
        }
        Ok(())
    }

    fn amplification(
        &self,
        c: &Calib,
        (sys, _): (&Systems, &Uploaded<Vec<u32>>),
        items: Range<usize>,
        y: &CpuVector,
        weights: &CpuVector,
        _: &mut Vec<C64>,
        out: &CpuScalars,
    ) -> Result<()> {
        let (y, weights) = (y.get(), weights.get());
        let per = weights.len() / self.items();
        for item in items {
            let data = &y[item * c.coils * c.plane.0 * c.plane.1..];
            let w = &weights[item * per..(item + 1) * per];
            if let Some(g) = percentile(c, sys, data, w, self.threads())? {
                out.put(item, g);
            }
        }
        Ok(())
    }

    fn scatter(
        &self,
        (sys, _): (&Systems, &Uploaded<Vec<u32>>),
        (coils, hw, centre): (usize, usize, usize),
        positions: &Vec<u32>,
        items: Range<usize>,
        weights: &CpuVector,
        kernels: &mut CpuVector,
    ) -> Result<()> {
        let weights = weights.get();
        let per = weights.len() / self.items();
        let kernels = output(kernels)?;
        for item in items {
            let k = &mut kernels[item * coils * coils * hw..(item + 1) * coils * coils * hw];
            k.fill(C32::default());
            for target in 0..sys.count() {
                for i in sys.start[target] as usize..sys.start[target + 1] as usize {
                    let column = sys.sources[i] as usize;
                    let (tap, source) = (column / coils, column % coils);
                    let at = (source * coils + target) * hw + positions[tap] as usize;
                    k[at] = weights[item * per + i];
                }
                k[(target * coils + target) * hw + centre].re -= 1.0;
            }
        }
        Ok(())
    }
}
