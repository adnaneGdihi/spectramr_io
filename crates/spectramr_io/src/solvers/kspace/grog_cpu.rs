//! [`Ops`] of [`super::grog`] on the host: one thread per item.

use super::grog::{Ops, Plan, Sizes};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::try_for_each_owned;
use crate::solvers::space::C32;
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};

/// `y = a x` for a row-major `c x c` `a`.
fn apply(a: &[C32], x: &[C32], y: &mut [C32]) {
    for (y, row) in y.iter_mut().zip(a.chunks_exact(x.len())) {
        *y = row.iter().zip(x).map(|(a, x)| a * x).sum();
    }
}

/// `x[i] *= exp(d l[i])`.
fn raise(l: &[C32], d: f32, x: &mut [C32]) {
    x.iter_mut().zip(l).for_each(|(x, l)| *x *= (l * d).exp());
}

impl Ops for CpuSpace<'_> {
    fn grog_host(
        &self,
        calibration: &CpuVector,
        trajectory: &CpuWeights,
    ) -> Result<Option<(Vec<C32>, Vec<f32>)>> {
        Ok(Some((
            calibration.get().to_vec(),
            trajectory.get().to_vec(),
        )))
    }

    fn grog(
        &self,
        sizes: &Sizes,
        plan: Option<&Plan>,
        y: &CpuVector,
        out: &mut CpuVector,
        counts: &mut CpuVector,
    ) -> Result<()> {
        let plan = plan.ok_or_else(|| Error::Runtime("grog: no plan on the host".into()))?;
        let (c, m, hw) = (sizes.coils, sizes.m, sizes.plane.0 * sizes.plane.1);
        let y = y.get();
        let jobs: Vec<_> = (out.get_mut()?.chunks_mut(c * hw))
            .zip(counts.get_mut()?.chunks_mut(hw))
            .enumerate()
            .collect();
        try_for_each_owned(
            jobs,
            self.threads(),
            |(item, (out, counts))| -> Result<()> {
                let pattern = if sizes.patterns == 1 { 0 } else { item };
                let offsets = &plan.offsets[pattern * (hw + 1)..][..hw + 1];
                let order = &plan.order[pattern * m..][..m];
                let shifts = &plan.shifts[pattern * m..][..m];
                let operators = &plan.operators[item * sizes.operators()..][..sizes.operators()];
                let (matrices, logs) = operators.split_at(3 * c * c);
                let (bw, rest) = matrices.split_at(c * c);
                let (middle, ah) = rest.split_at(c * c);
                let (lw, lh) = logs.split_at(c);
                let (mut x, mut t) = (vec![C32::default(); c], vec![C32::default(); c]);
                let mut moved = vec![C32::default(); m * c];
                for (s, to) in moved.chunks_mut(c).enumerate() {
                    x.iter_mut()
                        .enumerate()
                        .for_each(|(k, v)| *v = y[(item * c + k) * m + s]);
                    apply(bw, &x, &mut t);
                    raise(lw, shifts[s].im, &mut t);
                    apply(middle, &t, &mut x);
                    raise(lh, shifts[s].re, &mut x);
                    apply(ah, &x, to);
                }
                for (cell, pair) in offsets.windows(2).enumerate() {
                    let here = &order[pair[0] as usize..pair[1] as usize];
                    counts[cell] = C32::new(here.len() as f32, 0.0);
                    for k in 0..c {
                        let sum: C32 = here.iter().map(|&s| moved[s as usize * c + k]).sum();
                        out[k * hw + cell] = sum / (here.len().max(1) as f32);
                    }
                }
                Ok(())
            },
        )
    }
}
