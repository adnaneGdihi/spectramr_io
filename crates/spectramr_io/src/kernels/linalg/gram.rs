//! `G = x x^H / count` over coil rows: the coil covariance of `m4raw_noise._coil_covariance`
//! (`sel @ sel.conj().T / sel.shape[1]`, pooled over the leading axes) and of
//! `coil_compression.fit_svd_bases(solver="eigh")` (`bmm(x, x^H) / N`, one per slice).
//!
//! Each `(slice, leaf)` of [`LEAF`] columns sums its products in float64 in 4 interleaved lanes;
//! leaves are added in slice-then-leaf order. The order is fixed, so the result does not depend on
//! the thread count. The owners accumulate in their input dtype (complex64 `bmm`, complex128
//! matmul): the eigh-solver covariance therefore differs from the owner's by its float32 rounding.
//! No columns gives a NaN matrix, the owner's `0 / 0`. Scratch: `units x C (C + 1) / 2` complex
//! float64 (16 slices x 50 leaves x 136 pairs = 1.7 MiB for 16 coils over 320^2).

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::math::Real;
use super::{C64, Planes, Row};
use multiversion::multiversion;
use num_complex::Complex;
use std::ops::Range;

pub const LEAF: usize = 2048;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn dot_complex<T: Real>(x: &[Complex<T>], y: &[Complex<T>]) -> C64 {
    let (mut re, mut im) = ([0f64; 4], [0f64; 4]);
    let (xb, xt) = x.as_chunks::<4>();
    let (yb, yt) = y.as_chunks::<4>();
    for (a, b) in xb.iter().zip(yb) {
        for l in 0..4 {
            let (p, q) = (a[l].re.to_f64(), a[l].im.to_f64());
            let (r, s) = (b[l].re.to_f64(), b[l].im.to_f64());
            re[l] += p * r + q * s;
            im[l] += q * r - p * s;
        }
    }
    for (l, (a, b)) in xt.iter().zip(yt).enumerate() {
        let (p, q) = (a.re.to_f64(), a.im.to_f64());
        let (r, s) = (b.re.to_f64(), b.im.to_f64());
        re[l] += p * r + q * s;
        im[l] += q * r - p * s;
    }
    C64::new(
        (re[0] + re[1]) + (re[2] + re[3]),
        (im[0] + im[1]) + (im[2] + im[3]),
    )
}

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn dot_pairs<T: Real>(xr: &[T], xi: &[T], yr: &[T], yi: &[T]) -> C64 {
    let (mut re, mut im) = ([0f64; 4], [0f64; 4]);
    for q in 0..xr.len() {
        let l = q % 4;
        let (p, s0) = (xr[q].to_f64(), xi[q].to_f64());
        let (r, s) = (yr[q].to_f64(), yi[q].to_f64());
        re[l] += p * r + s0 * s;
        im[l] += s0 * r - p * s;
    }
    C64::new(
        (re[0] + re[1]) + (re[2] + re[3]),
        (im[0] + im[1]) + (im[2] + im[3]),
    )
}

fn value<T: Real>(r: &Row<'_, T>, q: usize) -> (f64, f64) {
    match r {
        Row::Complex(x) => (x[q].re.to_f64(), x[q].im.to_f64()),
        Row::Pairs(a, b) => (a[q].to_f64(), b[q].to_f64()),
    }
}

/// `sum_{q in cols, mask[q] != 0} x_q conj(y_q)`.
fn dot<T: Real>(x: Row<'_, T>, y: Row<'_, T>, cols: Range<usize>, mask: Option<&[u8]>) -> C64 {
    if let Some(m) = mask {
        let mut acc = C64::default();
        for q in cols.filter(|&q| m[q] != 0) {
            let ((p, s0), (r, s)) = (value(&x, q), value(&y, q));
            acc += C64::new(p * r + s0 * s, s0 * r - p * s);
        }
        return acc;
    }
    match (x, y) {
        (Row::Complex(a), Row::Complex(b)) => dot_complex(&a[cols.clone()], &b[cols]),
        (Row::Pairs(ar, ai), Row::Pairs(br, bi)) => dot_pairs(
            &ar[cols.clone()],
            &ai[cols.clone()],
            &br[cols.clone()],
            &bi[cols],
        ),
        _ => unreachable!("one array has one layout"),
    }
}

/// The hand-written leaf: the packed lower triangle of slice `p`'s Gram over `span` into `slot`.
#[allow(clippy::too_many_arguments)]
fn leaf_native<T: Real>(
    x: Planes<'_, T>,
    p: usize,
    c: usize,
    post: usize,
    span: Range<usize>,
    mask: Option<&[u8]>,
    slot: &mut [C64],
    _scratch: &mut Vec<C64>,
) -> Result<()> {
    if mask.is_none() {
        super::gram_tile::leaf(x, p, c, post, span, slot);
        return Ok(());
    }
    leaf_pairwise(x, p, c, post, span, mask, slot);
    Ok(())
}

/// The pair-by-pair leaf: the masked path, and the reference the tiled leaf is bitwise equal to.
pub(super) fn leaf_pairwise<T: Real>(
    x: Planes<'_, T>,
    p: usize,
    c: usize,
    post: usize,
    span: Range<usize>,
    mask: Option<&[u8]>,
    slot: &mut [C64],
) {
    let mut s = 0;
    for i in 0..c {
        for j in 0..=i {
            slot[s] = dot(
                x.row(p, i, c, post),
                x.row(p, j, c, post),
                span.clone(),
                mask,
            );
            s += 1;
        }
    }
}

type Leaf<T> = fn(
    Planes<'_, T>,
    usize,
    usize,
    usize,
    Range<usize>,
    Option<&[u8]>,
    &mut [C64],
    &mut Vec<C64>,
) -> Result<()>;

/// The coil Gram of `x` `(pre, coils, post)` over the columns `cols` (and `mask[q] != 0`, `mask`
/// indexing `post`) into `out`: `(pre, coils, coils)`, or `(coils, coils)` when `pooled`. Returns
/// the column count each matrix was divided by. Under the MKL backend (`kernels::backend`) each
/// leaf is one MKL `zherk`, and a required MKL that cannot open raises.
#[allow(clippy::too_many_arguments)]
pub fn gram_threads<T: Real>(
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    cols: Range<usize>,
    mask: Option<&[u8]>,
    pooled: bool,
    out: &mut [C64],
    threads: usize,
) -> Result<usize> {
    #[cfg(feature = "mkl")]
    if super::super::backend::use_mkl()? {
        let leaf: Leaf<T> = super::super::mkl::gram::leaf::<T>;
        return gram_with(x, shape, cols, mask, pooled, out, threads, leaf);
    }
    #[cfg(not(feature = "mkl"))]
    super::super::backend::use_mkl()?;
    gram_with(x, shape, cols, mask, pooled, out, threads, leaf_native::<T>)
}

/// [`gram_threads`] on the hand-written leaf: the reference the MKL build is measured against
/// until the owner re-pins its digests.
#[cfg(feature = "mkl")]
#[allow(clippy::too_many_arguments)]
pub fn gram_threads_native<T: Real>(
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    cols: Range<usize>,
    mask: Option<&[u8]>,
    pooled: bool,
    out: &mut [C64],
    threads: usize,
) -> Result<usize> {
    gram_with(x, shape, cols, mask, pooled, out, threads, leaf_native::<T>)
}

#[allow(clippy::too_many_arguments)]
fn gram_with<T: Real>(
    x: Planes<'_, T>,
    shape: (usize, usize, usize),
    cols: Range<usize>,
    mask: Option<&[u8]>,
    pooled: bool,
    out: &mut [C64],
    threads: usize,
    leaf_fn: Leaf<T>,
) -> Result<usize> {
    let (pre, c, post) = shape;
    x.check(pre, c, post)?;
    let mats = if pooled { 1 } else { pre };
    if cols.start > cols.end || cols.end > post || out.len() != mats * c * c {
        return Err(Error::Value(format!(
            "gram: columns {cols:?} of {post}, out {} (want {})",
            out.len(),
            mats * c * c
        )));
    }
    if mask.is_some_and(|m| m.len() != post) {
        return Err(Error::Value(format!(
            "gram: mask must have {post} elements"
        )));
    }
    let width = cols.len();
    let leaves = width.div_ceil(LEAF).max(1);
    let pairs = c * (c + 1) / 2;
    let mut buf = vec![C64::default(); pre * leaves * pairs];
    let bytes = pre * c * width * 2 * std::mem::size_of::<T>();
    let t = scoped_par::threads_for(bytes, threads);
    scoped_par::try_for_each_run(&mut buf, pairs, t, |first, run| -> Result<()> {
        let mut scratch = Vec::new();
        for (k, slot) in run.chunks_exact_mut(pairs.max(1)).enumerate() {
            let (p, leaf) = ((first + k) / leaves, (first + k) % leaves);
            let a = cols.start + leaf * LEAF;
            let span = a..(a + LEAF).min(cols.end);
            leaf_fn(x, p, c, post, span, mask, slot, &mut scratch)?;
        }
        Ok(())
    })?;
    let per = mask.map_or(width, |m| {
        m[cols.clone()].iter().filter(|&&v| v != 0).count()
    });
    let count = if pooled { per * pre } else { per };
    out.fill(C64::default());
    for p in 0..pre {
        let o = if pooled { 0 } else { p * c * c };
        for leaf in buf[p * leaves * pairs..(p + 1) * leaves * pairs].chunks_exact(pairs.max(1)) {
            let mut s = 0;
            for i in 0..c {
                for j in 0..=i {
                    out[o + i * c + j] += leaf[s];
                    s += 1;
                }
            }
        }
    }
    for m in out.chunks_exact_mut((c * c).max(1)) {
        for i in 0..c {
            for j in 0..=i {
                let v = m[i * c + j] / count as f64;
                m[i * c + j] = v;
                m[j * c + i] = v.conj();
            }
        }
    }
    Ok(count)
}
