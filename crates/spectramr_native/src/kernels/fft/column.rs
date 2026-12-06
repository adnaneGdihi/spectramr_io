//! The transform when the leading units are fewer than the threads and untransformed axes trail
//! the last transformed one (`(1, H, W, S)` over `(1, 2)`): each trailing index's sub-array is
//! gathered into a contiguous plane, transformed there by the same [`UnitPlan`], and scattered
//! back. Every line sees the same values and passes as on the per-unit path, so the output is
//! bitwise that path's at any thread count. Peak memory: one extra copy of the array.

use super::super::super::core::error::Result;
use super::super::super::core::scoped_par;
use super::plan::FftReal;
use super::{Conv, Dir, UnitPlan};
use num_complex::Complex;

/// Whether [`by_column`] should run: more threads than leading units and a trailing extent.
pub(super) fn wanted(lead: usize, tail: usize, bytes: usize, threads: usize) -> bool {
    tail > 1 && lead < threads && scoped_par::threads_for(bytes, threads) > 1
}

/// The transform of `sub` over `axes` for every `(lead, tail)` index of `dst`, viewed as
/// `(lead, sub..., tail)`; read from `src` when given, else in place.
#[allow(clippy::too_many_arguments)]
pub(super) fn by_column<T: FftReal>(
    src: Option<&[Complex<T>]>,
    dst: &mut [Complex<T>],
    sub: &[usize],
    axes: &[usize],
    tail: usize,
    dir: Dir,
    conv: Conv,
    threads: usize,
) -> Result<()> {
    let plan = UnitPlan::new(sub, axes, dir, conv);
    let n = plan.len();
    let unit = n * tail;
    let mut planes = vec![Complex::new(T::of(0.0), T::of(0.0)); dst.len()];
    {
        let from: &[Complex<T>] = src.unwrap_or(&*dst);
        scoped_par::try_for_each_run(&mut planes, n, threads, |first, run| -> Result<()> {
            let mut s = plan.scratch();
            for (k, p) in run.chunks_exact_mut(n).enumerate() {
                let (u, j) = ((first + k) / tail, (first + k) % tail);
                let col = &from[u * unit + j..];
                p.iter_mut()
                    .zip(col.iter().step_by(tail))
                    .for_each(|(v, &x)| *v = x);
                plan.run(None, p, &mut s);
            }
            Ok(())
        })?;
    }
    scoped_par::try_for_each_run(dst, tail, threads, |first, run| -> Result<()> {
        for (k, row) in run.chunks_exact_mut(tail).enumerate() {
            let (u, i) = ((first + k) / n, (first + k) % n);
            let at = u * unit + i;
            for (j, v) in row.iter_mut().enumerate() {
                *v = planes[at + j * n];
            }
        }
        Ok(())
    })
}
