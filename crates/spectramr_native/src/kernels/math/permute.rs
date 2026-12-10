//! `dst = src.permute(perm)` written C-contiguous, as `torch.permute(...).contiguous()`.
//!
//! Size-1 axes are dropped first (they move no data), so the common TorchIO -> canonical
//! conversion of a `D == 1` slice is a `memcpy`. When the source's innermost axis stays innermost
//! the kernel copies rows. Otherwise it is a transpose of the source-innermost axis `q` with the
//! flattened output axes after it, done in [`TILE`] x [`TILE`] tiles: each tile is read row by row from the
//! source into a buffer and written row by row from it, so a power-of-two source stride (an fMRI
//! frame) costs no cache-set conflicts. [`permute_map_threads`] applies an element map on the way
//! (a cast), so a cast and a permutation are one pass over memory.
//! Parallel over output slabs (rows, or tile rows of `q`) above `scoped_par::PAR_MIN_BYTES`; each
//! element is written once from one source element, so the result is independent of threads.
//! Peak memory: the output plus O(ndim) indices.
//! Not `core::strided`: that streams a borrowed view to a writer in bounded chunks, this fills a
//! whole output buffer in parallel tiles; both walk indices through `core::shape`.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::super::core::shape::{advance, c_strides, numel, permuted_shape, unravel};

/// Tile edge of the transpose: 32 x 32 x 16 B = 16 KiB per tile side, inside L1.
pub const TILE: usize = 32;

pub fn permute_threads<T: Copy + Send + Sync>(
    src: &[T],
    shape: &[usize],
    perm: &[usize],
    dst: &mut [T],
    threads: usize,
) -> Result<()> {
    walk(src, shape, perm, dst, &Same, threads)
}

/// `dst = f(src).permute(perm)`, C-contiguous: each element mapped once, on its way to `dst`.
pub fn permute_map_threads<S, D, F>(
    src: &[S],
    shape: &[usize],
    perm: &[usize],
    dst: &mut [D],
    f: F,
    threads: usize,
) -> Result<()>
where
    S: Copy + Send + Sync,
    D: Copy + Send + Sync,
    F: Fn(S) -> D + Sync,
{
    walk(src, shape, perm, dst, &By(f), threads)
}

/// The element map of a walk: one element, and one contiguous run (a `memcpy` for [`Same`]).
trait Map<S, D>: Sync {
    fn one(&self, v: S) -> D;
    fn run(&self, out: &mut [D], from: &[S]);
}

struct Same;
impl<T: Copy> Map<T, T> for Same {
    #[inline(always)]
    fn one(&self, v: T) -> T {
        v
    }
    #[inline(always)]
    fn run(&self, out: &mut [T], from: &[T]) {
        out.copy_from_slice(from);
    }
}

struct By<F>(F);
impl<S: Copy, D, F: Fn(S) -> D + Sync> Map<S, D> for By<F> {
    #[inline(always)]
    fn one(&self, v: S) -> D {
        (self.0)(v)
    }
    #[inline(always)]
    fn run(&self, out: &mut [D], from: &[S]) {
        for (o, &v) in out.iter_mut().zip(from) {
            *o = (self.0)(v);
        }
    }
}

fn walk<S, D, M>(
    src: &[S],
    shape: &[usize],
    perm: &[usize],
    dst: &mut [D],
    f: &M,
    threads: usize,
) -> Result<()>
where
    S: Copy + Send + Sync,
    D: Copy + Send + Sync,
    M: Map<S, D>,
{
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
    let t = scoped_par::threads_for(std::mem::size_of_val(dst), threads);
    let Some(&(inner_n, inner_s)) = axes.last() else {
        f.run(dst, src);
        return Ok(());
    };
    if axes.len() == 1 && inner_s == 1 {
        return scoped_par::try_for_each_run(dst, 1, t, |first, run| -> Result<()> {
            f.run(run, &src[first..first + run.len()]);
            Ok(())
        });
    }
    if inner_s == 1 {
        // Rows: the source's innermost axis stays innermost.
        let lead: Vec<usize> = axes[..axes.len() - 1].iter().map(|a| a.0).collect();
        let lstr: Vec<usize> = axes[..axes.len() - 1].iter().map(|a| a.1).collect();
        return scoped_par::try_for_each_run(dst, inner_n, t, |first, run| -> Result<()> {
            let mut idx = unravel(first, &lead);
            for row in run.chunks_exact_mut(inner_n) {
                let o: usize = idx.iter().zip(&lstr).map(|(i, s)| i * s).sum();
                f.run(row, &src[o..o + inner_n]);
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
    // A last axis shorter than a tile row (a CFL reversal ends on its coil or echo axis) gives
    // short scattered writes: tile q against a flattened suffix instead, when q fills a tile.
    let mut split = last;
    while dims[q] >= TILE && split > q + 1 && d_str[split - 1] < TILE {
        split -= 1;
    }
    if split < last {
        return walk_flat(src, dst, f, (&axes, &dims, &d_str), (q, split, unit), t);
    }
    let pre_dims = &dims[..q];
    let mid: Vec<usize> = (q + 1..last).collect();
    let mid_dims: Vec<usize> = mid.iter().map(|&a| dims[a]).collect();
    let mid_count: usize = mid_dims.iter().product();
    let (qn, q_d) = (dims[q], d_str[q]);
    let fill = f.one(src[0]);
    scoped_par::try_for_each_run(dst, unit, t, |first, run| -> Result<()> {
        // buf[qi * TILE + k]: source row `k` of the tile, transposed.
        let mut buf = [fill; TILE * TILE];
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
                    let qw = TILE.min(qn - qb);
                    for lb in (0..inner_n).step_by(TILE) {
                        let lw = TILE.min(inner_n - lb);
                        for k in 0..lw {
                            let at = s0 + qb + (lb + k) * inner_s;
                            for (qi, &v) in src[at..at + qw].iter().enumerate() {
                                buf[qi * TILE + k] = f.one(v);
                            }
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

/// The transpose of [`walk`] with q tiled against the flattened output axes `split..`: contiguous
/// in `dst` for one q and mid index, so every tile row is written `TILE` wide.
fn walk_flat<S, D, M>(
    src: &[S],
    dst: &mut [D],
    f: &M,
    (axes, dims, d_str): (&[(usize, usize)], &[usize], &[usize]),
    (q, split, unit): (usize, usize, usize),
    t: usize,
) -> Result<()>
where
    S: Copy + Send + Sync,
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

pub fn permute_into<T: Copy + Send + Sync>(
    src: &[T],
    shape: &[usize],
    perm: &[usize],
    dst: &mut [T],
) -> Result<()> {
    let t = scoped_par::threads()?;
    permute_threads(src, shape, perm, dst, t)
}

fn permute_typed<const N: usize>(
    s: &[u8],
    shape: &[usize],
    p: &[usize],
    d: &mut [u8],
    t: usize,
) -> Result<()> {
    let (s, _) = s.as_chunks::<N>();
    let (d, _) = d.as_chunks_mut::<N>();
    permute_threads(s, shape, p, d, t)
}

/// A permutation of elements of `itemsize` bytes: one copy kernel per element size, whatever
/// the dtype. Callers that serve only some dtypes refuse the others before calling.
pub fn permute_bytes(
    src: &[u8],
    itemsize: usize,
    shape: &[usize],
    perm: &[usize],
    dst: &mut [u8],
    threads: usize,
) -> Result<()> {
    match itemsize {
        1 => permute_typed::<1>(src, shape, perm, dst, threads),
        2 => permute_typed::<2>(src, shape, perm, dst, threads),
        4 => permute_typed::<4>(src, shape, perm, dst, threads),
        8 => permute_typed::<8>(src, shape, perm, dst, threads),
        16 => permute_typed::<16>(src, shape, perm, dst, threads),
        n => Err(Error::Unsupported(format!("elements of {n} bytes"))),
    }
}
