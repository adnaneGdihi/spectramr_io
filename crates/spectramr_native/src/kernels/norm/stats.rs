//! The statistics a normalization divides by: mean and unbiased std (`kernels::math::reduce`,
//! float64 accumulation), min and max (`kernels::select`), the paired magnitude of k-space, and
//! the robust quantile scale (`kernels::select::quantile_torch`, bitwise `robust_quantile`).

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::math::Real;
use super::super::math::elementwise::clamp;
use super::super::math::reduce::{self, Ddof};
use super::super::select::{
    Ordered, QUANTILE_MAX_ELEMS, RankReal, decimated_len, min_max_by_threads, quantile_torch,
};
use std::borrow::Cow;

/// `x`, or the elements where `mask` is non-zero.
pub fn selected<'a, T: Copy>(x: &'a [T], mask: Option<&[u8]>) -> Result<Cow<'a, [T]>> {
    match mask {
        None => Ok(Cow::Borrowed(x)),
        Some(m) if m.len() != x.len() => Err(Error::Value(format!(
            "mask: {} elements against {}",
            m.len(),
            x.len()
        ))),
        Some(m) => Ok(Cow::Owned(
            x.iter()
                .zip(m)
                .filter(|(_, k)| **k != 0)
                .map(|(v, _)| *v)
                .collect(),
        )),
    }
}

/// Mean and unbiased std of `x` (or of its masked elements).
pub fn mean_std<T: Real>(x: &[T], mask: Option<&[u8]>, threads: usize) -> Result<(T, T)> {
    let v = selected(x, mask)?;
    Ok((
        reduce::mean(&v, threads)?,
        reduce::std(&v, Ddof::Unbiased, threads)?,
    ))
}

/// Minimum and maximum, NaN-propagating as torch's `min()` / `max()`.
pub fn min_max<T: Real + Ordered>(x: &[T], threads: usize) -> Result<(T, T)> {
    if let Some(&n) = x.iter().find(|v| Real::is_nan(**v)) {
        return Ok((n, n));
    }
    min_max_by_threads(x, threads, |v| v)
        .ok_or_else(|| Error::Value("min/max of an empty array".into()))
}

/// `sqrt(re^2 + im^2 + eps)` of `(pre, 2, post)` stacked pairs into `(pre, post)`.
pub fn stacked_magnitude<T: Real>(
    x: &[T],
    pre: usize,
    post: usize,
    eps: f64,
    out: &mut [T],
    threads: usize,
) -> Result<()> {
    super::check_pairs(x.len(), 2 * out.len(), pre, post)?;
    let e = T::from_f64(eps);
    scoped_par::try_for_each_run(out, post, threads, |first, rows| -> Result<()> {
        for (k, d) in rows.chunks_exact_mut(post).enumerate() {
            let p = first + k;
            let (re, im) = (
                &x[2 * p * post..(2 * p + 1) * post],
                &x[(2 * p + 1) * post..(2 * p + 2) * post],
            );
            for ((o, &a), &b) in d.iter_mut().zip(re).zip(im) {
                *o = (a * a + b * b + e).sqrt();
            }
        }
        Ok(())
    })
}

/// `clamp(robust_quantile(m, q), min=floor)`.
pub fn quantile_scale<T: Real + RankReal>(m: &[T], q: f64, floor: f64) -> Result<T> {
    let mut scratch = vec![
        m.first().copied().unwrap_or(<T as Real>::ZERO);
        decimated_len(m.len(), QUANTILE_MAX_ELEMS)
    ];
    let s = quantile_torch(m, q, QUANTILE_MAX_ELEMS, &mut scratch)?;
    Ok(clamp(s, Some(<T as Real>::from_f64(floor)), None))
}

/// The elements of a row-major array of `shape` inside `[start, start + len)` on two axes
/// `d1 < d2`, in row-major order (`narrow(d1).narrow(d2).flatten()`).
pub fn crop2<T: Copy>(
    x: &[T],
    shape: &[usize],
    d: (usize, usize),
    start: (usize, usize),
    len: (usize, usize),
) -> Result<Vec<T>> {
    let n: usize = shape.iter().product();
    if n != x.len()
        || d.0 >= d.1
        || d.1 >= shape.len()
        || start.0 + len.0 > shape[d.0]
        || start.1 + len.1 > shape[d.1]
    {
        return Err(Error::Value(format!(
            "crop {start:?}+{len:?} on axes {d:?} of {shape:?}"
        )));
    }
    let (pre, n1) = (shape[..d.0].iter().product::<usize>(), shape[d.0]);
    let (mid, n2) = (shape[d.0 + 1..d.1].iter().product::<usize>(), shape[d.1]);
    let post: usize = shape[d.1 + 1..].iter().product();
    let mut out = Vec::with_capacity(pre * len.0 * mid * len.1 * post);
    for a in 0..pre {
        for i in start.0..start.0 + len.0 {
            for m in 0..mid {
                let base = (((a * n1 + i) * mid + m) * n2 + start.1) * post;
                out.extend_from_slice(&x[base..base + len.1 * post]);
            }
        }
    }
    Ok(out)
}
