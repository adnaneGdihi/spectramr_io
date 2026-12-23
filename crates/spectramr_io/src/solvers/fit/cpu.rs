//! The lane's host helpers: tables, the dealing of planes and the pixel loop of the engines.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, CpuVector};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{threads_for, try_for_each_owned};

/// The least pivot [`factor`] takes of the engines' equilibrated normal matrices.
pub(super) const PIVOT: f64 = 1e-10;

/// Pixels one task solves.
const RUN: usize = 1024;
/// Work of one run of an expensive fit, so that a few hundred voxels still use every thread.
const RUN_WORK: usize = 1 << 22;

pub fn table(len: usize, values: Option<&[f64]>) -> Result<Vec<f64>> {
    match values {
        None => Ok(vec![0.0; len]),
        Some(v) if v.len() == len => Ok(v.to_vec()),
        Some(v) => Err(Error::Runtime(format!(
            "a table of {len} values was given {}",
            v.len()
        ))),
    }
}

/// Cholesky of the equilibrated `p x p` normal matrix (lower part), in place, with the scaling;
/// `None` on a small pivot.
#[inline(always)]
pub(super) fn factor<const N: usize>(
    n: &mut [[f64; N]; N],
    p: usize,
    floor: f64,
) -> Option<[f64; N]> {
    let mut d = [0.0; N];
    for j in 0..p {
        if n[j][j] <= 0.0 || !n[j][j].is_finite() {
            return None;
        }
        d[j] = 1.0 / n[j][j].sqrt();
    }
    for j in 0..p {
        for k in 0..=j {
            n[j][k] *= d[j] * d[k];
        }
    }
    for j in 0..p {
        for k in 0..=j {
            let mut v = n[j][k];
            for l in 0..k {
                v -= n[j][l] * n[k][l];
            }
            if j == k {
                if v.is_nan() || v <= floor {
                    return None;
                }
                n[j][j] = v.sqrt();
            } else {
                n[j][k] = v / n[k][k];
            }
        }
    }
    Some(d)
}

/// `a . b` in eight partial sums.
#[inline(always)]
pub(super) fn dot(a: &[f64], b: &[f64]) -> f64 {
    let ((a8, a1), (b8, b1)) = (a.as_chunks::<8>(), b.as_chunks::<8>());
    let mut sum = [0.0; 8];
    for (a, b) in a8.iter().zip(b8) {
        (0..8).for_each(|i| sum[i] += a[i] * b[i]);
    }
    let tail: f64 = a1.iter().zip(b1).map(|(a, b)| a * b).sum();
    sum.iter().sum::<f64>() + tail
}

/// Adds `J^T J` (lower) and `J^T r` of the columns `jac` over the rows of `res`; returns `||res||^2`.
#[inline(always)]
pub(super) fn accumulate<const R: usize, const N: usize>(
    jac: &[[f64; R]],
    res: &[f64],
    a: &mut [[f64; N]; N],
    g: &mut [f64; N],
) -> f64 {
    let n = res.len();
    for (j, column) in jac.iter().enumerate() {
        g[j] += dot(&column[..n], res);
        for (l, other) in jac[..=j].iter().enumerate() {
            a[j][l] += dot(&column[..n], &other[..n]);
        }
    }
    dot(res, res)
}

/// Solves with what [`factor`] left; `b` becomes the solution.
#[inline(always)]
pub(super) fn substitute<const N: usize>(
    n: &[[f64; N]; N],
    d: &[f64; N],
    b: &mut [f64; N],
    p: usize,
) {
    for j in 0..p {
        b[j] *= d[j];
    }
    for j in 0..p {
        for l in 0..j {
            b[j] -= n[j][l] * b[l];
        }
        b[j] /= n[j][j];
    }
    for j in (0..p).rev() {
        for l in j + 1..p {
            b[j] -= n[l][j] * b[l];
        }
        b[j] /= n[j][j];
    }
    for j in 0..p {
        b[j] *= d[j];
    }
}

/// `(sqrt(5) - 1) / 2`.
const GOLD: f64 = 0.618_033_988_749_894_9;

/// The bracket of a maximum of `score` after `steps` golden sections of `[lo, hi]`.
#[inline(always)]
pub(super) fn golden(
    (mut lo, mut hi): (f64, f64),
    steps: u32,
    mut score: impl FnMut(f64) -> f64,
) -> (f64, f64) {
    let (mut a, mut b) = (hi - GOLD * (hi - lo), lo + GOLD * (hi - lo));
    let (mut fa, mut fb) = (score(a), score(b));
    for _ in 0..steps {
        if fa > fb {
            (hi, b, fb) = (b, a, fa);
            a = hi - GOLD * (hi - lo);
            fa = score(a);
        } else {
            (lo, a, fa) = (a, b, fb);
            b = lo + GOLD * (hi - lo);
            fb = score(b);
        }
    }
    (lo, hi)
}

impl CpuSpace<'_> {
    pub(super) fn deal(&self, hw: usize, src: &CpuVector, out: &mut [CpuVector]) -> Result<()> {
        let src = src.get();
        let per_item = self.per_item(src.len())?;
        let mut at = 0;
        for x in out {
            let x = x.get_mut()?;
            let n = self.per_item(x.len())?;
            if !n.is_multiple_of(hw) || at + n > per_item {
                return Err(Error::Runtime(format!(
                    "an output of {n} elements at plane offset {at} of {per_item}"
                )));
            }
            for (i, item) in x.chunks_mut(n.max(1)).enumerate() {
                item.copy_from_slice(&src[i * per_item + at..][..n]);
            }
            at += n;
        }
        Ok(())
    }

    /// `f(item, pixel, values)` over every pixel, `values` its `planes` entries of the output
    /// `(items, planes, h, w)`; the imaginary parts come from the second half of `values`.
    pub(in crate::solvers) fn pixels(
        &self,
        (planes, hw): (usize, usize),
        out: &mut [C32],
        work: usize,
        f: impl Fn(usize, usize, &mut [C32]) + Sync,
    ) -> Result<()> {
        let n = self.per_item(out.len())?;
        if n != planes * hw || hw == 0 {
            return Err(Error::Value(format!(
                "{n} elements per item, not {planes} planes of {hw}"
            )));
        }
        let t = threads_for(work.saturating_mul(out.len()), self.threads());
        // At least one run per thread.
        let even = (hw * (out.len() / n)).div_ceil(t);
        let run = (RUN_WORK / work.max(1)).clamp(1, RUN).min(even.max(1));
        let mut tasks = Vec::new();
        for (item, v) in out.chunks_mut(n).enumerate() {
            let mut runs: Vec<_> = v.chunks_mut(hw).map(|p| p.chunks_mut(run)).collect();
            for start in (0..hw).step_by(run) {
                let rows: Vec<&mut [C32]> = runs.iter_mut().filter_map(Iterator::next).collect();
                tasks.push((item, start, rows));
            }
        }
        try_for_each_owned(tasks, t, |(item, start, mut rows)| {
            let mut v = vec![C32::default(); planes];
            for k in 0..rows[0].len() {
                f(item, start + k, &mut v);
                rows.iter_mut().zip(&v).for_each(|(r, v)| r[k] = *v);
            }
            Ok(())
        })
    }
}
