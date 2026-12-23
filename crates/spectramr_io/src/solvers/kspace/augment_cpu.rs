//! [`Ops`] of [`super::augment`] on host slices.

use super::augment::{Ops, PHASE_FLOOR, mirrored};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_run};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, same};

impl Ops for CpuSpace<'_> {
    fn conjugate_coils(
        &self,
        coils: usize,
        (h, w): (usize, usize),
        mirror: bool,
        x: &CpuVector,
        out: &mut CpuVector,
    ) -> Result<()> {
        let (hw, half) = (h * w, self.items() * coils * h * w);
        let (x, out) = (x.get(), out.get_mut()?);
        same("coil data", x.len(), half)?;
        same("doubled coil data", out.len(), 2 * half)?;
        self.each(out, |item, at, run| {
            let (from, mut k) = (at - 2 * item * coils * hw, 0);
            // One row segment at a time, so the loops over its samples have no branch.
            while k < run.len() {
                let e = from + k;
                let (c, p) = (e / hw % coils, e % hw);
                let (i, j) = (p / w, p % w);
                let n = (w - j).min(run.len() - k);
                let plane = &x[(item * coils + c) * hw..][..hw];
                let segment = &mut run[k..k + n];
                if e < coils * hw {
                    segment.copy_from_slice(&plane[p..p + n]);
                } else if mirror {
                    let line = &plane[mirrored(i, h) * w..][..w];
                    for (t, o) in segment.iter_mut().enumerate() {
                        *o = line[mirrored(j + t, w)].conj();
                    }
                } else {
                    for (o, v) in segment.iter_mut().zip(&plane[p..p + n]) {
                        *o = v.conj();
                    }
                }
                k += n;
            }
        })
    }

    fn unit(&self, x: &CpuVector, out: &mut CpuVector) -> Result<()> {
        let x = x.get();
        // One plane per item.
        let plane = (x.len() / self.items().max(1)).max(1);
        let mut low = vec![0.0f32; x.len() / plane];
        let t = threads_for(std::mem::size_of_val(x), self.threads());
        try_for_each_run(&mut low, 1, t, |first, run| {
            for (k, l) in run.iter_mut().enumerate() {
                let p = &x[(first + k) * plane..][..plane];
                *l = PHASE_FLOOR * p.iter().fold(0.0, |m, v| v.re.hypot(v.im).max(m));
            }
            Ok::<(), Error>(())
        })?;
        self.each(out.get_mut()?, |_, at, run| {
            for (k, (o, v)) in run.iter_mut().zip(&x[at..]).enumerate() {
                let r = v.re.hypot(v.im);
                let kept = r > low[(at + k) / plane];
                *o = if kept { *v / r } else { C32::new(1.0, 0.0) };
            }
        })
    }
}
