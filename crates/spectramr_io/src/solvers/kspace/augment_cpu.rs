//! [`Ops`] of [`super::augment`] on host slices.

use super::augment::{Ops, PHASE_FLOOR, mirrored};
use crate::core::error::{Error, Result};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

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
        if x.len() != half || out.len() != 2 * half {
            return Err(Error::Value(format!(
                "{} and {} elements for {coils} coils and their conjugates",
                x.len(),
                out.len()
            )));
        }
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

    fn unit(&self, plane: usize, x: &CpuVector, out: &mut CpuVector) -> Result<()> {
        let x = x.get();
        let low: Vec<f32> = (x.chunks(plane.max(1)))
            .map(|p| PHASE_FLOOR * p.iter().fold(0.0, |m, v| v.re.hypot(v.im).max(m)))
            .collect();
        self.each(out.get_mut()?, |_, at, run| {
            for (k, (o, v)) in run.iter_mut().zip(&x[at.clone()]).enumerate() {
                let r = v.re.hypot(v.im);
                let kept = r > low[(at.start + k) / plane.max(1)];
                *o = if kept { *v / r } else { C32::new(1.0, 0.0) };
            }
        })
    }

    fn imaginary(&self, x: &CpuVector, out: &mut CpuVector) -> Result<()> {
        let x = x.get();
        self.each(out.get_mut()?, |_, at, run| {
            for (o, v) in run.iter_mut().zip(&x[at..]) {
                *o = C32::new(0.0, v.im);
            }
        })
    }
}
