//! Selection kernels: k-th value, the two owners' quantile rules, min/max, top-k, stable argsort.
//!
//! Owners matched (all bitwise, sequential, so trivially independent of the thread count):
//! - `torch.kthvalue` ([`kth`]) and `core/quantile.py::robust_quantile` ([`quantile_torch`]);
//! - `np.percentile` as `data/volumes/rescale.py::RescaleIntensity` calls it ([`percentile_numpy`]);
//! - `torch.min`/`max` and `np.min`/`max` over a whole array ([`min_max`]): NaN propagates;
//! - `torch.topk(largest, sorted=True)` ([`topk_into`]): NaN counts as the largest value, ties
//!   are returned in index order (torch leaves the tie order unspecified);
//! - `np.argsort(kind="stable")` ([`argsort_into`]): ascending, NaN last, `-0.0 == 0.0`.
//!
//! Order rule and the zero caveat: `order.rs`. Selection is `select_nth_unstable_by` (O(n) worst
//! case); no full sort except in argsort and on the k selected by top-k.
//! Scratch: kth and the quantiles take one copy of the input (`n` elements of `T`); top-k takes
//! `n` indices (`8 n` bytes); argsort sorts its own output and allocates nothing besides the
//! standard library's merge buffer (`<= n / 2` indices).
//! Dtypes: f32, f64 everywhere; the integer dtypes for kth, min/max, top-k and argsort (torch's
//! quantile rejects integers and `RescaleIntensity` casts to float32 first).

use super::super::core::error::{Error, Result};
pub mod order;
pub mod quantile;
#[cfg(test)]
mod tests;

pub use order::{Elem, cmp, kth};
pub use quantile::{QUANTILE_MAX_ELEMS, Real, decimated_len, percentile_numpy, quantile_torch};

use std::cmp::Ordering;

/// `(min, max)` of `x`; both NaN when any element is NaN. The first of equal extrema wins.
pub fn min_max<T: Elem>(x: &[T]) -> Result<(T, T)> {
    let Some(&first) = x.first() else {
        return Err(Error::Value("min/max of an empty array".into()));
    };
    if first.is_nan() {
        return Ok((first, first));
    }
    let (mut lo, mut hi) = (first, first);
    for &v in &x[1..] {
        if v.is_nan() {
            return Ok((v, v));
        }
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    Ok((lo, hi))
}

/// The `k` largest (`largest`) or smallest values of `x` in sorted order, and their indices.
/// `scratch` holds `x.len()` indices.
pub fn topk_into<T: Elem>(
    x: &[T],
    k: usize,
    largest: bool,
    values: &mut [T],
    indices: &mut [i64],
    scratch: &mut [usize],
) -> Result<()> {
    let n = x.len();
    if k > n {
        return Err(Error::Value(format!(
            "selected index k = {k} out of range for {n} elements"
        )));
    }
    if values.len() != k || indices.len() != k || scratch.len() != n {
        return Err(Error::Value(
            "topk: values and indices must hold k, scratch n".into(),
        ));
    }
    if k == 0 {
        return Ok(());
    }
    for (i, s) in scratch.iter_mut().enumerate() {
        *s = i;
    }
    let order = |a: &usize, b: &usize| -> Ordering {
        let o = cmp(x[*a], x[*b]);
        let o = if largest { o.reverse() } else { o };
        o.then(a.cmp(b))
    };
    if k < n {
        scratch.select_nth_unstable_by(k - 1, order);
    }
    let head = &mut scratch[..k];
    head.sort_unstable_by(order);
    for ((v, i), &s) in values.iter_mut().zip(indices.iter_mut()).zip(head.iter()) {
        *v = x[s];
        *i = s as i64;
    }
    Ok(())
}

/// Stable ascending argsort of `x` into `out` (NaN last, the two zeros equal).
pub fn argsort_into<T: Elem>(x: &[T], out: &mut [i64]) -> Result<()> {
    if out.len() != x.len() {
        return Err(Error::Value(format!(
            "out has {} elements, x {}",
            out.len(),
            x.len()
        )));
    }
    if i64::try_from(x.len()).is_err() {
        return Err(Error::Value("array too long for int64 indices".into()));
    }
    for (i, o) in out.iter_mut().enumerate() {
        *o = i as i64;
    }
    out.sort_by(|a, b| cmp(x[*a as usize], x[*b as usize]));
    Ok(())
}
