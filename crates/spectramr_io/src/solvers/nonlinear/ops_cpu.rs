//! The host half of the lane's backend operations.

use super::super::cpu_loops::{cdot, sub_scaled};
use super::super::space::{C32, Space};
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{map_runs, threads_for, try_for_each_owned};

use super::Ops;

/// Elements of one chunk of a dot, the unit a thread takes.
const BLOCK: usize = 4096;

/// `f(item, first element of the window, chunk)` over the chunks of the window `from..from + len`
/// of every `each`-long item of `y`; [`CpuSpace::each`] would leave the windows on few threads.
fn windows(
    y: &mut [C32],
    (each, from, len): (usize, usize, usize),
    threads: usize,
    f: impl Fn(usize, usize, &mut [C32]) + Sync,
) -> Result<()> {
    if from + len > each {
        return Err(Error::Value(format!(
            "window {from}+{len} outside an item of {each}"
        )));
    }
    if len == 0 {
        return Ok(());
    }
    let parts: Vec<(usize, usize, &mut [C32])> = (y.chunks_exact_mut(each).enumerate())
        .flat_map(|(i, v)| {
            (v[from..][..len].chunks_mut(BLOCK).enumerate()).map(move |(k, c)| (i, k * BLOCK, c))
        })
        .collect();
    let bytes = 2 * parts.len() * len.min(BLOCK) * std::mem::size_of::<C32>();
    try_for_each_owned(parts, threads_for(bytes, threads), |(i, at, c)| {
        f(i, at, c);
        Ok(())
    })
}

/// `V^H r` over the vectors of `kept`, each of `r`'s length, the chunks on `threads`.
pub(in crate::solvers) fn coefficients(kept: &[C32], r: &[C32], threads: usize) -> Vec<(f64, f64)> {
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
    acc
}

/// `r -= sum_j coef[item][j] v_j` with the vectors of `basis`; an item without coefficients keeps
/// its bits.
pub(in crate::solvers) fn subtract(
    s: &CpuSpace<'_>,
    basis: &[C32],
    coef: &[Vec<(f64, f64)>],
    r: &mut [C32],
) -> Result<()> {
    let (n, each) = (s.per_item(r.len())?, s.per_item(basis.len())?);
    s.each(r, |i, at, chunk| {
        let from = at - i * n;
        for (j, &(re, im)) in coef[i].iter().enumerate() {
            let v = &basis[i * each + j * n + from..][..chunk.len()];
            sub_scaled(C32::new(re as f32, im as f32), v, chunk);
        }
    })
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
        windows(y, (ny, to, len), self.threads(), |i, at, out| {
            out.copy_from_slice(&x[i * nx + from + at..][..out.len()]);
        })
    }

    fn rss(&self, p: &CpuVector<'a>, divide: bool, x: &mut CpuVector<'a>) -> Result<()> {
        let (hw, p) = (self.per_item(p.get().len())?, p.get());
        let x = x.get_mut()?;
        let n = self.per_item(x.len())?;
        self.each(x, |i, at, chunk| {
            for (k, v) in chunk.iter_mut().enumerate() {
                let r = p[i * hw + (at - i * n + k) % hw].re.sqrt();
                *v *= match divide {
                    false => r,
                    true if r > 0.0 => r.recip(),
                    true => 0.0,
                };
            }
        })
    }

    fn conj(&self, x: &CpuVector<'a>, y: &mut CpuVector<'a>) -> Result<()> {
        let x = x.get();
        self.each(y.get_mut()?, |_, at, chunk| {
            (chunk.iter_mut().zip(&x[at..])).for_each(|(o, v)| *o = v.conj());
        })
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
        let units: Vec<f32> = (size2.iter())
            .map(|&v| {
                if v > 0.0 {
                    v.sqrt().recip() as f32
                } else {
                    0.0
                }
            })
            .collect();
        windows(basis, (each, slot * n, n), self.threads(), |i, at, kept| {
            (kept.iter_mut().zip(&r[i * n + at..])).for_each(|(v, r)| *v = *r * units[i]);
        })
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
        let coef: Vec<Vec<(f64, f64)>> = (r.chunks(n.max(1)).enumerate())
            .map(|(i, item)| match active[i] == 0.0 {
                true => Vec::new(),
                false => coefficients(&basis[i * each..][..k * n], item, threads),
            })
            .collect();
        subtract(self, basis, &coef, r)
    }
}
