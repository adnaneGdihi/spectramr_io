//! The host half of the lane's backend operations.

use super::super::space::{C32, Space};
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::error::Result;

use super::Ops;

/// `v^H r`, accumulated in float64.
fn dot(v: &[C32], r: &[C32]) -> C32 {
    let (mut re, mut im) = (0.0, 0.0);
    for (v, r) in v.iter().zip(r) {
        let (a, b, c, d) = (
            f64::from(v.re),
            f64::from(v.im),
            f64::from(r.re),
            f64::from(r.im),
        );
        re += a * c + b * d;
        im += a * d - b * c;
    }
    C32::new(re as f32, im as f32)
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
        for (i, item) in r.chunks_mut(n.max(1)).enumerate() {
            if active[i] == 0.0 {
                continue;
            }
            let kept = || basis[i * each..][..k * n].chunks(n.max(1));
            let coef: Vec<C32> = kept().map(|v| dot(v, item)).collect();
            for (v, c) in kept().zip(coef) {
                (item.iter_mut().zip(v)).for_each(|(r, v)| *r -= c * v);
            }
        }
        Ok(())
    }
}
