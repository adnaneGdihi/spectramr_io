//! Selection kernels: k-th value, the two owners' quantile rules, min/max, top-k, stable argsort.
//!
//! Owners matched (all bitwise and independent of the thread count):
//! - `torch.kthvalue` ([`kth`]) and `core/quantile.py::robust_quantile` ([`quantile_torch`],
//!   [`quantile_torch_threads`]);
//! - `np.percentile` as `data/volumes/rescale.py::RescaleIntensity` calls it ([`percentile_numpy`]);
//! - `torch.min`/`max` and `np.min`/`max` over a whole array ([`min_max`]): NaN propagates;
//! - `torch.topk(largest, sorted=True)` ([`topk_into`]): NaN counts as the largest value, ties
//!   are returned in index order (torch leaves the tie order unspecified);
//! - `np.argsort(kind="stable")` ([`argsort_into`]): ascending, NaN last, `-0.0 == 0.0`.
//!
//! The row-batched forms (`rows.rs`) select along the last axis and state the tie rule the
//! production bindings promise: lower index first among equal values.
//!
//! Order rule and the zero caveat: `order.rs`. Selection is `select_nth_unstable_by` (O(n) worst
//! case); no full sort except in argsort and on the k selected by top-k.
//! Scratch: kth, `quantile_torch` and the percentile take one copy of the input (`n` elements of
//! `T`); `quantile_torch_threads` copies only the elements near its ranks (`bracket.rs`); top-k takes
//! `n` indices (`8 n` bytes); argsort sorts its own output and allocates nothing besides the
//! standard library's merge buffer (`<= n / 2` indices).
//! SIMD: the two streaming passes, [`min_max_by`] and the bracket's count-and-gather
//! (`bracket.rs`), are dispatched at run time to AVX-512 or AVX2; the rest has no SIMD variant:
//! the radix histogram and partition (`order.rs`) scatter by key, `select_nth_unstable_by` and
//! the top-k/argsort sorts branch on the data, and the quantile rules only combine a few ranks.
//! Dtypes: f32, f64 everywhere; the integer dtypes for kth, min/max, top-k and argsort (torch's
//! quantile rejects integers and `RescaleIntensity` casts to float32 first).

use super::super::core::error::{Error, Result};
use super::super::core::scoped_par::{self, PAR_MIN_BYTES};
use super::super::kernels::math::Real;
use multiversion::multiversion;
pub mod bracket;
pub mod order;
pub mod quantile;
pub mod rows;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_ends;
#[cfg(test)]
mod tests_ends_fast;
#[cfg(test)]
mod tests_extrema;
#[cfg(test)]
mod tests_radix;
#[cfg(test)]
mod tests_rows;

pub use order::{Ordered, cmp, kth};
pub use quantile::{
    QUANTILE_MAX_ELEMS, decimated_len, percentile_numpy, quantile_torch, quantile_torch_threads,
};
pub use rows::{argsort_rows_into, kth_rows_into, topk_rows_into};

use std::cmp::Ordering;

/// `(min, max)` of `x` ordered by `key`: once a key is NaN that element is both results (the
/// first NaN wins), and the first of equal extrema wins, so `-0.0` and `0.0` keep their order.
/// `None` for an empty `x`. This is the one whole-array extremum rule of the library.
pub fn min_max_by<T: Copy, K: Ordered>(x: &[T], key: impl Fn(T) -> K) -> Option<(T, T)> {
    extrema(x, key)
}

/// Lanes of the extremum scan: two AVX2 vectors of float32.
const LANES: usize = 16;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn extrema<T: Copy, K: Ordered, F: Fn(T) -> K>(x: &[T], key: F) -> Option<(T, T)> {
    let k0 = key(*x.first()?);
    let (mut lo, mut hi) = ([k0; LANES], [k0; LANES]);
    let mut nan = false;
    // Only keys are reduced, in lanes; a NaN key compares false, so it never moves lo or hi.
    let mut scan = |c: &[T]| {
        for ((lo, hi), &v) in lo.iter_mut().zip(&mut hi).zip(c) {
            let k = key(v);
            nan |= k.is_nan();
            *lo = if k < *lo { k } else { *lo };
            *hi = if k > *hi { k } else { *hi };
        }
    };
    let (body, tail) = x.as_chunks::<LANES>();
    body.iter().for_each(|c| scan(c));
    scan(tail);
    if nan {
        let v = *x.iter().find(|&&v| key(v).is_nan())?;
        return Some((v, v));
    }
    let lo = lo.into_iter().fold(k0, |a, k| if k < a { k } else { a });
    let hi = hi.into_iter().fold(k0, |a, k| if k > a { k } else { a });
    // The first element holding each extreme key: the tie rule, which the lanes do not keep.
    let first = |m: K| {
        let hit = |c: &[T]| c.iter().fold(false, |any, &v| any | (key(v) == m));
        let at = x.chunks(4 * LANES).find(|c| hit(c))?;
        at.iter().copied().find(|&v| key(v) == m)
    };
    Some((first(lo)?, first(hi)?))
}

/// `key(x).abs().amax().clamp(min=floor)` over `x` ([`min_max_by`]'s rule, so a NaN is kept):
/// torch's peak magnitude in the key's precision, the one owner. 0 then `floor` when empty.
pub fn peak_abs<T: Copy, K: Real + Ordered>(x: &[T], key: impl Fn(T) -> K, floor: K) -> K {
    let mag = |v: T| key(v).abs();
    floored(min_max_by(x, mag).map_or(K::ZERO, |(_, hi)| mag(hi)), floor)
}

/// [`peak_abs`] over `threads` runs, the same value for every thread count.
pub fn peak_abs_threads<T: Copy + Send + Sync, K: Real + Ordered>(
    x: &[T],
    threads: usize,
    key: impl Fn(T) -> K + Sync,
    floor: K,
) -> K {
    let mag = |v: T| key(v).abs();
    floored(
        min_max_by_threads(x, threads, mag).map_or(K::ZERO, |(_, hi)| mag(hi)),
        floor,
    )
}

fn floored<K: Real>(m: K, floor: K) -> K {
    if Real::is_nan(m) || m >= floor {
        m
    } else {
        floor
    }
}

/// [`min_max_by`] over `threads` contiguous runs, merged in run order; the result does not
/// depend on `threads`.
pub fn min_max_by_threads<T: Copy + Send + Sync, K: Ordered>(
    x: &[T],
    threads: usize,
    key: impl Fn(T) -> K + Sync,
) -> Option<(T, T)> {
    let n = threads.min(std::mem::size_of_val(x) / PAR_MIN_BYTES).max(1);
    let parts = scoped_par::map_runs(x, n, |c| min_max_by(c, &key));
    let mut acc: Option<(T, T)> = None;
    for (lo, hi) in parts.into_iter().flatten() {
        acc = Some(match acc {
            None => (lo, hi),
            Some((a, _)) if key(a).is_nan() => return acc,
            Some(_) if key(lo).is_nan() => return Some((lo, hi)),
            Some((a, b)) => (
                if key(lo) < key(a) { lo } else { a },
                if key(hi) > key(b) { hi } else { b },
            ),
        });
    }
    acc
}

/// `(min, max)` of `x` ([`min_max_by`] on the values themselves).
pub fn min_max<T: Ordered>(x: &[T]) -> Result<(T, T)> {
    min_max_by(x, |v| v).ok_or_else(|| Error::Value("min/max of an empty array".into()))
}

/// The `k` largest (`largest`) or smallest values of `x` in sorted order, and their indices.
/// `scratch` holds `x.len()` indices.
pub fn topk_into<T: Ordered>(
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
pub fn argsort_into<T: Ordered>(x: &[T], out: &mut [i64]) -> Result<()> {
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
