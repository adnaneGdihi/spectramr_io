//! [`Ops`] on host slices.

use super::calib::{Systems, Uploaded};
use super::stencil::{Factor, Ops};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};
use crate::kernels::linalg::gram::gram_threads;
use crate::kernels::linalg::mix::mix_threads;
use crate::kernels::linalg::{C64, Planes, PlanesMut};
use crate::solvers::space::{C32, Coef, Space};
use crate::solvers::space_cpu::{CpuScalars, CpuSpace, CpuVector};
use std::ops::Range;

/// Points one dense product fills at most.
const BLOCK: usize = 1024;

/// The runs of equal `which`, cut to at most [`BLOCK`] points.
fn runs(which: &[u32]) -> Vec<Range<usize>> {
    let (mut out, mut from) = (Vec::new(), 0);
    for q in 1..=which.len() {
        if q == which.len() || which[q] != which[from] || q - from == BLOCK {
            out.push(from..q);
            from = q;
        }
    }
    out
}

impl Ops for CpuSpace<'_> {
    fn stencil_scratch(&self, _: usize) -> Result<Vec<C64>> {
        Ok(Vec::new())
    }

    fn stencil_gram(
        &self,
        (origins, rows): (&Vec<u32>, usize),
        (columns, u): (&Vec<u32>, usize),
        items: Range<usize>,
        y: &CpuVector,
        _: &mut Vec<C64>,
        gram: &mut Vec<C64>,
    ) -> Result<()> {
        let y = y.get();
        let n = self.per_item(y.len())?;
        let mut a = vec![C32::default(); u * rows];
        for item in items {
            let data = &y[item * n..(item + 1) * n];
            let parts: Vec<_> = a.chunks_mut(rows.max(1)).zip(columns).collect();
            let t = threads_for(16 * u * rows, self.threads());
            try_for_each_owned(parts, t, |(column, &offset)| {
                for (v, &r) in column.iter_mut().zip(origins) {
                    *v = data[r.wrapping_add(offset) as usize];
                }
                Ok::<(), Error>(())
            })?;
            let out = &mut gram[item * u * u..(item + 1) * u * u];
            let x = Planes::Complex(&a[..]);
            gram_threads(x, (1, u, rows), 0..rows, None, false, out, self.threads())?;
            // As `calib_gram`: a a^H / rows with the columns of A as its rows.
            out.iter_mut().for_each(|v| *v = v.conj() * rows as f64);
        }
        Ok(())
    }

    fn stencil_fill(
        &self,
        (sys, _): (&Systems, &Uploaded<Vec<u32>>),
        columns: &Vec<u32>,
        (points, which, count): (&Vec<u32>, &Vec<u32>, usize),
        outs: &Vec<u32>,
        items: Range<usize>,
        y: &CpuVector,
        weights: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (y, weights) = (y.get(), weights.get());
        let (n, per) = (self.per_item(y.len())?, self.per_item(weights.len())?);
        let out = out.get_mut()?;
        let (into, nt) = (self.per_item(out.len())?, sys.nt);
        let runs = runs(&which[..count]);
        let mut values = vec![C32::default(); nt * count];
        for item in items {
            let data = &y[item * n..(item + 1) * n];
            let (mut parts, mut rest) = (Vec::new(), &mut values[..]);
            for run in &runs {
                let (mine, more) = rest.split_at_mut(nt * run.len());
                parts.push((run.clone(), mine));
                rest = more;
            }
            let t = threads_for(16 * sys.largest() * nt * count, self.threads());
            try_for_each_owned(parts, t, |(run, result)| {
                let k = which[run.start] as usize;
                let (from, size, many) = (sys.start[k] as usize, sys.size(k), run.len());
                let mut source = Vec::with_capacity(size * many);
                for &c in &sys.sources[from..from + size] {
                    let offset = columns[c as usize];
                    let seen = points[run.clone()].iter();
                    source.extend(seen.map(|p| data[p.wrapping_add(offset) as usize]));
                }
                let m = &weights[item * per + from * nt..][..size * nt];
                let x = Planes::Complex(&source[..]);
                let result = PlanesMut::Complex(result);
                mix_threads(m, false, x, (1, size, many), nt, result, 1)
            })?;
            let planes = &mut out[item * into..(item + 1) * into];
            let mut at = 0;
            for run in &runs {
                for &o in outs.iter() {
                    for &p in &points[run.clone()] {
                        planes[o.wrapping_add(p) as usize] = values[at];
                        at += 1;
                    }
                }
            }
        }
        Ok(())
    }

    fn coil_products(
        &self,
        (coils, k): (usize, usize),
        (maps, leads): (&CpuVector, usize),
        out: &mut CpuVector,
    ) -> Result<()> {
        let (maps, out) = (maps.get(), out.get_mut()?);
        let n = self.per_item(out.len())?;
        let hw = n / (coils + 1);
        let one = C32::new(1.0, 0.0);
        self.each(out, |item, first, chunk| {
            let m = &maps[item % leads * coils * hw..][..coils * hw];
            let value = |c: usize, p: usize| if c == coils { one } else { m[c * hw + p] };
            for (e, v) in chunk.iter_mut().enumerate() {
                let at = first + e - item * n;
                *v = value(k, at % hw).conj() * value(at / hw, at % hw);
            }
        })
    }

    fn lag_gram(
        &self,
        (channels, k, taps): (usize, usize, usize),
        lags: &Vec<u32>,
        cross: &CpuVector,
        gram: &mut Vec<C64>,
    ) -> Result<()> {
        let cross = cross.get();
        let n = self.per_item(cross.len())?;
        let (hw, u) = (n / channels, channels * taps);
        for item in 0..self.items() {
            let data = &cross[item * n..(item + 1) * n];
            for a in 0..taps {
                let row = &mut gram[item * u * u + (a * channels + k) * u..][..u];
                for (e, v) in row.iter_mut().enumerate() {
                    let z = data[e % channels * hw + lags[a * taps + e / channels] as usize];
                    *v = C64::new(f64::from(z.re), f64::from(z.im));
                }
            }
        }
        Ok(())
    }

    fn compose(
        &self,
        (coils, centre): (usize, usize),
        given: Option<&CpuVector>,
        y: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (y, out) = (y.get(), out.get_mut()?);
        let n = self.per_item(y.len())?;
        let hw = n / coils;
        for (item, out) in out.chunks_mut(n + hw).enumerate() {
            let data = &y[item * n..(item + 1) * n];
            let (all, sum) = out.split_at_mut(n);
            all.copy_from_slice(data);
            sum.fill(C32::default());
            for (c, plane) in data.chunks(hw).enumerate() {
                let turn = match given {
                    Some(v) => v.get()[item * coils + c],
                    None => {
                        let z = plane[centre];
                        let size = f64::from(z.re).hypot(f64::from(z.im));
                        let part = |v: f32| if size > 0.0 { f64::from(v) / size } else { 0.0 };
                        C32::new(part(z.re) as f32, -part(z.im) as f32)
                    }
                };
                (sum.iter_mut().zip(plane)).for_each(|(s, z)| *s += turn * z);
            }
        }
        Ok(())
    }

    fn products(
        &self,
        (coils, hw): (usize, usize),
        f: Factor,
        k: Coef<CpuScalars>,
        y: &CpuVector,
        at: usize,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (y, out) = (y.get(), out.get_mut()?);
        let per = self.per_item(out.len())?;
        for (item, out) in out.chunks_mut(per).enumerate() {
            let k = k.at(item);
            let data = &y[item * coils * hw..(item + 1) * coils * hw];
            let planes = out[at * hw..(at + coils) * hw].chunks_mut(hw);
            for (plane, x) in planes.zip(data.chunks(hw)) {
                for (p, v) in plane.iter_mut().enumerate() {
                    let z = match f {
                        Factor::Nothing => x[p],
                        Factor::Ahead { ahead, run } if p % run + ahead < run => {
                            x[p] * x[p + ahead]
                        }
                        Factor::Ahead { .. } => C32::default(),
                    };
                    *v = C32::new((k * f64::from(z.re)) as f32, (k * f64::from(z.im)) as f32);
                }
            }
        }
        Ok(())
    }
}
