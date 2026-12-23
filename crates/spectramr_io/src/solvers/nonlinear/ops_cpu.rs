//! The host half of the lane's backend operations.

use super::super::cpu_loops::cdot;
use super::super::space::{C32, Space};
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::error::Result;
use crate::core::scoped_par::{map_runs, threads_for};

use super::Ops;

/// Elements of one chunk of a dot, the unit a thread takes.
const BLOCK: usize = 4096;

/// `V^H r` over the vectors of `kept`, each of `r`'s length, the chunks on `threads`.
fn coefficients(kept: &[C32], r: &[C32], threads: usize) -> Vec<C32> {
    let n = r.len().max(1);
    let parts: Vec<(usize, usize)> = (0..kept.len() / n)
        .flat_map(|j| (0..n).step_by(BLOCK).map(move |k| (j, k)))
        .collect();
    let threads = threads_for(16 * kept.len(), threads);
    let sums = map_runs(&parts, threads, |run| {
        (run.iter())
            .map(|&(j, k)| {
                let to = (k + BLOCK).min(n);
                cdot(&kept[j * n + k..j * n + to], &r[k..to])
            })
            .collect::<Vec<_>>()
    });
    let mut acc = vec![(0.0, 0.0); kept.len() / n];
    for (&(j, _), v) in parts.iter().zip(sums.iter().flatten()) {
        acc[j] = (acc[j].0 + v.0, acc[j].1 + v.1);
    }
    (acc.iter())
        .map(|&(re, im)| C32::new(re as f32, im as f32))
        .collect()
}

impl<'a> Ops for CpuSpace<'a> {
    fn part(
        &self,
        (x, from): (&CpuVector<'a>, usize),
        (y, to): (&mut CpuVector<'a>, usize),
        len: usize,
    ) -> Result<()> {
        let (nx, x) = (self.per_item(x.get().len())?, x.get());
        let y = y.get_mut()?;
        let ny = self.per_item(y.len())?;
        for (i, out) in y.chunks_mut(ny.max(1)).enumerate() {
            out[to..to + len].copy_from_slice(&x[i * nx + from..][..len]);
        }
        Ok(())
    }

    fn rss(&self, p: &CpuVector<'a>, divide: bool, x: &mut CpuVector<'a>) -> Result<()> {
        let (hw, p) = (self.per_item(p.get().len())?, p.get());
        let x = x.get_mut()?;
        let n = self.per_item(x.len())?;
        for (i, item) in x.chunks_mut(n.max(1)).enumerate() {
            for (e, v) in item.iter_mut().enumerate() {
                let r = p[i * hw + e % hw].re.sqrt();
                *v *= match divide {
                    false => r,
                    true if r > 0.0 => r.recip(),
                    true => 0.0,
                };
            }
        }
        Ok(())
    }

    fn conj(&self, x: &CpuVector<'a>, y: &mut CpuVector<'a>) -> Result<()> {
        for (v, o) in x.get().iter().zip(y.get_mut()?) {
            *o = v.conj();
        }
        Ok(())
    }

    fn keep(
        &self,
        r: &CpuVector<'a>,
        size2: &<CpuSpace<'a> as Space>::Scalars,
        (basis, slot): (&mut CpuVector<'a>, usize),
    ) -> Result<()> {
        let (n, r, size2) = (self.per_item(r.get().len())?, r.get(), size2.get());
        let basis = basis.get_mut()?;
        let each = self.per_item(basis.len())?;
        for (i, item) in basis.chunks_mut(each.max(1)).enumerate() {
            let unit = if size2[i] > 0.0 {
                size2[i].sqrt().recip() as f32
            } else {
                0.0
            };
            let kept = &mut item[slot * n..][..n];
            (kept.iter_mut().zip(&r[i * n..])).for_each(|(v, r)| *v = *r * unit);
        }
        Ok(())
    }

    fn remove(
        &self,
        (basis, k): (&CpuVector<'a>, usize),
        active: &<CpuSpace<'a> as Space>::Scalars,
        r: &mut CpuVector<'a>,
        _: &mut CpuVector<'a>,
    ) -> Result<()> {
        let (basis, active) = (basis.get(), active.get());
        let r = r.get_mut()?;
        let (n, each) = (self.per_item(r.len())?, self.per_item(basis.len())?);
        let threads = self.threads();
        let coef: Vec<Vec<C32>> = (r.chunks(n.max(1)).enumerate())
            .map(|(i, item)| match active[i] == 0.0 {
                true => Vec::new(),
                false => coefficients(&basis[i * each..][..k * n], item, threads),
            })
            .collect();
        self.each(r, |i, at, chunk| {
            let from = at - i * n;
            for (j, &c) in coef[i].iter().enumerate() {
                let v = &basis[i * each + j * n + from..][..chunk.len()];
                (chunk.iter_mut().zip(v)).for_each(|(r, v)| *r -= c * v);
            }
        })?;
        Ok(())
    }
}
