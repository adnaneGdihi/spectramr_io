//! The host half of the lane's backend operations.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::error::Result;

use super::Ops;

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

    fn turn(&self, conj: bool, x: &CpuVector<'a>, y: &mut CpuVector<'a>) -> Result<()> {
        let x = x.get();
        for (v, o) in x.iter().zip(y.get_mut()?) {
            *o = if conj {
                v.conj()
            } else {
                C32::new(-v.im, v.re)
            };
        }
        Ok(())
    }
}
