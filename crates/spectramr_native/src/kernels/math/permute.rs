//! `dst = src.permute(perm)` written C-contiguous, as `torch.permute(...).contiguous()`.
//!
//! Size-1 axes are dropped first (they move no data), so the common TorchIO -> canonical
//! conversion of a `D == 1` slice is a `memcpy`. When the source's innermost axis stays innermost
//! the kernel copies rows. Otherwise it is a transpose of the source-innermost axis `q` with the
//! output-innermost axis, done in [`TILE`] x [`TILE`] tiles so both sides stream cache lines.
//! Parallel over output slabs (rows, or tile rows of `q`) above `scoped_par::PAR_MIN_BYTES`; each
//! element is written once from one source element, so the result is independent of threads.
//! Peak memory: the output plus O(ndim) indices.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::super::core::scoped_par::PAR_MIN_BYTES;
use super::super::super::core::shape::{c_strides, numel};
use super::gather::{advance, unravel};

/// Tile edge of the transpose: 32 x 32 x 16 B = 16 KiB per tile side, inside L1.
pub const TILE: usize = 32;

/// `perm` checked to be a permutation of `0..ndim`; returns the output shape.
pub fn permuted_shape(shape: &[usize], perm: &[usize]) -> Result<Vec<usize>> {
    let mut seen = vec![false; shape.len()];
    if perm.len() != shape.len() {
        return Err(Error::Value(format!(
            "perm {perm:?} for a {}-D array",
            shape.len()
        )));
    }
    for &p in perm {
        match seen.get_mut(p) {
            Some(s) if !*s => *s = true,
            _ => {
                return Err(Error::Value(format!(
                    "{perm:?} is not a permutation of 0..{}",
                    shape.len()
                )));
            }
        }
    }
    Ok(perm.iter().map(|&p| shape[p]).collect())
}

pub fn permute_threads<T: Copy + Send + Sync>(
    src: &[T],
    shape: &[usize],
    perm: &[usize],
    dst: &mut [T],
    threads: usize,
) -> Result<()> {
    permuted_shape(shape, perm)?;
    let n = numel(shape, 1)?;
    if src.len() != n || dst.len() != n {
        return Err(Error::Value(format!(
            "shape {shape:?} holds {n} elements; input {} output {}",
            src.len(),
            dst.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    // Output axes that move data, with the source stride of each.
    let s_str = c_strides(shape);
    let mut axes: Vec<(usize, usize)> = Vec::with_capacity(perm.len());
    for &p in perm.iter().filter(|&&p| shape[p] > 1) {
        // An axis that directly follows the previous one in the source merges into it.
        match axes.last_mut() {
            Some(prev) if prev.1 == shape[p] * s_str[p] => *prev = (prev.0 * shape[p], s_str[p]),
            _ => axes.push((shape[p], s_str[p])),
        }
    }
    let t = if std::mem::size_of_val(dst) < PAR_MIN_BYTES {
        1
    } else {
        threads
    };
    if axes.len() == 1 && axes[0].1 == 1 {
        return scoped_par::try_for_each_run(dst, 1, t, |first, run| -> Result<()> {
            run.copy_from_slice(&src[first..first + run.len()]);
            Ok(())
        });
    }
    let Some(&(inner_n, inner_s)) = axes.last() else {
        dst.copy_from_slice(src);
        return Ok(());
    };
    if inner_s == 1 {
        // Rows: the source's innermost axis stays innermost.
        let lead: Vec<usize> = axes[..axes.len() - 1].iter().map(|a| a.0).collect();
        let lstr: Vec<usize> = axes[..axes.len() - 1].iter().map(|a| a.1).collect();
        return scoped_par::try_for_each_run(dst, inner_n, t, |first, run| -> Result<()> {
            let mut idx = unravel(first, &lead);
            for row in run.chunks_exact_mut(inner_n) {
                let o: usize = idx.iter().zip(&lstr).map(|(i, s)| i * s).sum();
                row.copy_from_slice(&src[o..o + inner_n]);
                advance(&mut idx, &lead);
            }
            Ok(())
        });
    }
    // Transpose: `q` is the output axis whose source stride is 1; tile it against the last.
    let q = axes
        .iter()
        .position(|a| a.1 == 1)
        .ok_or_else(|| Error::Value("internal: no unit-stride axis".into()))?;
    let dims: Vec<usize> = axes.iter().map(|a| a.0).collect();
    let d_str = c_strides(&dims);
    let last = axes.len() - 1;
    // A unit is one output slab of the axes before q: contiguous in `dst`.
    let unit = if q == 0 { n } else { d_str[q - 1] };
    let pre_dims = &dims[..q];
    let mid: Vec<usize> = (q + 1..last).collect();
    let mid_dims: Vec<usize> = mid.iter().map(|&a| dims[a]).collect();
    let mid_count: usize = mid_dims.iter().product();
    let (qn, q_d) = (dims[q], d_str[q]);
    scoped_par::try_for_each_run(dst, unit, t, |first, run| -> Result<()> {
        let mut pre = unravel(first, pre_dims);
        for slab in run.chunks_exact_mut(unit) {
            let s_pre: usize = pre.iter().zip(&axes).map(|(i, a)| i * a.1).sum();
            let mut m = vec![0usize; mid.len()];
            for _ in 0..mid_count {
                let s0 = s_pre
                    + mid
                        .iter()
                        .zip(&m)
                        .map(|(&a, i)| i * axes[a].1)
                        .sum::<usize>();
                let d0: usize = mid.iter().zip(&m).map(|(&a, i)| i * d_str[a]).sum();
                for qb in (0..qn).step_by(TILE) {
                    for lb in (0..inner_n).step_by(TILE) {
                        let le = (lb + TILE).min(inner_n);
                        for qi in qb..(qb + TILE).min(qn) {
                            let row = &mut slab[d0 + qi * q_d + lb..d0 + qi * q_d + le];
                            for (k, o) in row.iter_mut().enumerate() {
                                *o = src[s0 + qi + (lb + k) * inner_s];
                            }
                        }
                    }
                }
                advance(&mut m, &mid_dims);
            }
            advance(&mut pre, pre_dims);
        }
        Ok(())
    })
}

pub fn permute_into<T: Copy + Send + Sync>(
    src: &[T],
    shape: &[usize],
    perm: &[usize],
    dst: &mut [T],
) -> Result<()> {
    let t = scoped_par::threads()?;
    permute_threads(src, shape, perm, dst, t)
}
