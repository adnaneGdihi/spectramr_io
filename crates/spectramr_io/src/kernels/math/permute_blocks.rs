//! The transposes of [`super::permute`]'s walk whose tiles are not `TILE` x `TILE`.
//!
//! - [`walk_flat`]: `q` (the output axis of source stride 1) against the flattened output axes after
//!   it, when the last output axis is shorter than a tile row; also every large transpose, which it
//!   turns in the blocks of `permute_pack.rs`.
//! - [`walk_block`]: a short `q` (fewer than `TILE` elements, as the re/im axis of interleaved
//!   complex) whose source run continues along the output axis `r` just above the innermost one
//!   (`r`'s source stride is `dims[q]`). M4Raw's `reps_stacked`, `(S, C, H, W, 2) -> (C, 2, H, W, S)`,
//!   is that shape: a `TILE` tile would hold 2 x 18 elements read from addresses 2 MiB apart. The
//!   block reads, per innermost index, one contiguous source run of `b` steps of `r` times `q`,
//!   and writes, per `q` index, `b` contiguous output rows; `b` keeps the block inside L1.
//!
//! Each output element is written once from one source element, as in the walk, so the result is
//! bitwise the walk's and independent of threads (`tests_permute_blocks.rs`).

use super::super::super::core::dtype::Sample;
use super::super::super::core::error::Result;
use super::super::super::core::scoped_par;
use super::super::super::core::shape::{advance, unravel};
use super::permute::{Map, TILE};
use super::permute_pack::Pack;

/// Bytes of one [`walk_block`] buffer: `b` rows of the innermost axis, per `q` index.
const BLOCK_BYTES: usize = 16 << 10;

/// The axes of a walk's transpose: `(axes as (extent, source stride), dims, output strides)`.
pub(super) type Axes<'a> = (&'a [(usize, usize)], &'a [usize], &'a [usize]);

/// Whether [`walk_block`] serves this transpose: a short `q` whose source run continues along the
/// output axis just above the innermost.
pub(super) fn blocks(axes: &[(usize, usize)], q: usize) -> bool {
    let last = axes.len() - 1;
    axes[q].0 < TILE && last > q + 1 && axes[last - 1].1 == axes[q].0
}

/// The transpose of the walk with a short `q`, blocked along `r = last - 1` (see the module doc).
pub(super) fn walk_block<S, D, M>(
    src: &[S],
    dst: &mut [D],
    f: &M,
    (axes, dims, d_str): Axes<'_>,
    (q, unit): (usize, usize),
    t: usize,
) -> Result<()>
where
    S: Copy + Send + Sync,
    D: Copy + Send + Sync,
    M: Map<S, D>,
{
    let last = axes.len() - 1;
    let r = last - 1;
    let (qn, q_d) = (dims[q], d_str[q]);
    let (rn, ln, l_s) = (dims[r], dims[last], axes[last].1);
    let b = (BLOCK_BYTES / (qn * ln * std::mem::size_of::<D>()).max(1)).clamp(1, rn);
    let pre_dims = &dims[..q];
    let mid: Vec<usize> = (q + 1..r).collect();
    let mid_dims: Vec<usize> = mid.iter().map(|&a| dims[a]).collect();
    let mid_count: usize = mid_dims.iter().product();
    let fill = f.one(src[0]);
    scoped_par::try_for_each_run(dst, unit, t, |first, run| -> Result<()> {
        // buf[(qi * b + j) * ln + k]: for each q index, `b` output rows of `ln` elements.
        let mut buf = vec![fill; qn * b * ln];
        let mut pre = unravel(first, pre_dims);
        let mut m = vec![0usize; mid.len()];
        for slab in run.chunks_exact_mut(unit) {
            let s_pre: usize = pre.iter().zip(axes).map(|(i, a)| i * a.1).sum();
            m.fill(0);
            for _ in 0..mid_count {
                let s0 = s_pre
                    + mid
                        .iter()
                        .zip(&m)
                        .map(|(&a, i)| i * axes[a].1)
                        .sum::<usize>();
                let d0: usize = mid.iter().zip(&m).map(|(&a, i)| i * d_str[a]).sum();
                for r0 in (0..rn).step_by(b) {
                    let bw = b.min(rn - r0);
                    for k in 0..ln {
                        let at = s0 + r0 * qn + k * l_s;
                        for (j, run_q) in src[at..at + bw * qn].chunks_exact(qn).enumerate() {
                            for (qi, &v) in run_q.iter().enumerate() {
                                buf[(qi * b + j) * ln + k] = f.one(v);
                            }
                        }
                    }
                    for qi in 0..qn {
                        let (o, from) = (d0 + qi * q_d + r0 * ln, qi * b * ln);
                        slab[o..o + bw * ln].copy_from_slice(&buf[from..from + bw * ln]);
                    }
                }
                advance(&mut m, &mid_dims);
            }
            advance(&mut pre, pre_dims);
        }
        Ok(())
    })
}

/// The transpose of the walk with q against the flattened output axes `split..`, which are contiguous
/// in `dst` for one q and mid index: a tile row is written `TILE` wide, and a packed block's row as
/// wide as the block.
pub(super) fn walk_flat<S, D, M>(
    src: &[S],
    dst: &mut [D],
    f: &M,
    (axes, dims, d_str): Axes<'_>,
    (q, split, unit): (usize, usize, usize),
    t: usize,
) -> Result<()>
where
    S: Sample + Send + Sync,
    D: Copy + Send + Sync,
    M: Map<S, D>,
{
    let pre_dims = &dims[..q];
    let mid: Vec<usize> = (q + 1..split).collect();
    let mid_dims: Vec<usize> = mid.iter().map(|&a| dims[a]).collect();
    let mid_count: usize = mid_dims.iter().product();
    let l_dims = &dims[split..];
    let l_str: Vec<usize> = axes[split..].iter().map(|a| a.1).collect();
    let (qn, q_d, l_len) = (dims[q], d_str[q], d_str[split - 1]);
    let fill = f.one(src[0]);
    scoped_par::try_for_each_run(dst, unit, t, |first, run| -> Result<()> {
        let mut buf = [fill; TILE * TILE];
        let mut pack = Pack::for_transpose(src, (qn, l_len));
        let mut pre = unravel(first, pre_dims);
        let mut li = vec![0usize; l_dims.len()];
        let mut m = vec![0usize; mid.len()];
        for slab in run.chunks_exact_mut(unit) {
            let s_pre: usize = pre.iter().zip(axes).map(|(i, a)| i * a.1).sum();
            m.fill(0);
            for _ in 0..mid_count {
                let s0 = s_pre
                    + mid
                        .iter()
                        .zip(&m)
                        .map(|(&a, i)| i * axes[a].1)
                        .sum::<usize>();
                let d0: usize = mid.iter().zip(&m).map(|(&a, i)| i * d_str[a]).sum();
                if let Some(p) = &mut pack {
                    let mut off = 0;
                    let start = |k| {
                        if k == 0 {
                            off = 0;
                            li.fill(0);
                        }
                        let at = off;
                        step(&mut li, &mut off, l_dims, &l_str);
                        at
                    };
                    p.turn(&src[s0..], start, &mut slab[d0..], q_d, f);
                    advance(&mut m, &mid_dims);
                    continue;
                }
                for qb in (0..qn).step_by(TILE) {
                    let qw = TILE.min(qn - qb);
                    li.fill(0);
                    let mut off = 0usize;
                    for lb in (0..l_len).step_by(TILE) {
                        let lw = TILE.min(l_len - lb);
                        for k in 0..lw {
                            let at = s0 + qb + off;
                            for (qi, &v) in src[at..at + qw].iter().enumerate() {
                                buf[qi * TILE + k] = f.one(v);
                            }
                            step(&mut li, &mut off, l_dims, &l_str);
                        }
                        for qi in 0..qw {
                            let o = d0 + (qb + qi) * q_d + lb;
                            slab[o..o + lw].copy_from_slice(&buf[qi * TILE..qi * TILE + lw]);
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

/// Next C-order index of `dims`, carrying the source offset `off` along with it.
#[inline(always)]
fn step(idx: &mut [usize], off: &mut usize, dims: &[usize], strides: &[usize]) {
    for a in (0..idx.len()).rev() {
        idx[a] += 1;
        *off += strides[a];
        if idx[a] < dims[a] {
            return;
        }
        *off -= dims[a] * strides[a];
        idx[a] = 0;
    }
}
