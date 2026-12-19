//! Row-batched selection: `x` is `rows` contiguous rows of `n = x.len() / rows` elements, and each
//! row is selected on its own, as `torch.topk` / `torch.kthvalue` / `torch.sort` do along `dim=-1`.
//!
//! Tie rule (the documented one of the library, on every backend that claims it): among equal
//! values the lower index comes first, for `largest` and smallest alike; every NaN is equal and
//! above `+inf`; `-0.0 == 0.0`. torch leaves the tie order of `topk` and of an unstable `sort`
//! unspecified, so equal values may come back in a different index order there.

use super::super::super::core::error::{Error, Result};
use super::order::{Ordered, cmp, stats_at};
use super::topk_into;
use std::cmp::Ordering;

/// The row length of `x` split into `rows` rows; refuses `rows == 0` and a ragged split.
pub fn row_len(len: usize, rows: usize) -> Result<usize> {
    if rows == 0 || !len.is_multiple_of(rows) {
        return Err(Error::Value(format!(
            "{len} elements do not split into {rows} rows"
        )));
    }
    Ok(len / rows)
}

/// [`topk_into`] on each row: `values` and `indices` hold `rows * k` (row-major), indices into
/// the row. One scratch of `n` indices serves every row.
pub fn topk_rows_into<T: Ordered>(
    x: &[T],
    rows: usize,
    largest: bool,
    values: &mut [T],
    indices: &mut [i64],
) -> Result<()> {
    let n = row_len(x.len(), rows)?;
    let k = row_len(values.len(), rows)?;
    if indices.len() != values.len() {
        return Err(Error::Value(
            "topk: values and indices must hold rows * k".into(),
        ));
    }
    if k == 0 {
        return Ok(());
    }
    if k > n {
        return Err(Error::Value(format!(
            "selected index k = {k} out of range for {n} elements"
        )));
    }
    let mut scratch = vec![0usize; n];
    for ((r, v), i) in x
        .chunks_exact(n)
        .zip(values.chunks_exact_mut(k))
        .zip(indices.chunks_exact_mut(k))
    {
        topk_into(r, k, largest, v, i, &mut scratch)?;
    }
    Ok(())
}

/// The `k`-th smallest (0-based) of each row into `out` (`rows` long); NaN is the largest value.
pub fn kth_rows_into<T: Ordered>(x: &[T], k: usize, out: &mut [T]) -> Result<()> {
    let n = row_len(x.len(), out.len())?;
    if k >= n {
        return Err(Error::Value(format!(
            "k = {k} out of range for {n} elements"
        )));
    }
    let mut scratch = vec![x[0]; n];
    for (r, o) in x.chunks_exact(n).zip(out.iter_mut()) {
        scratch.copy_from_slice(r);
        let mut v = [r[0]];
        stats_at(&mut scratch, &[k], &mut v);
        *o = v[0];
    }
    Ok(())
}

/// Stable argsort of each row into `out` (same length, indices into the row): ascending with NaN
/// last, or `descending` with NaN first; equal values keep their index order either way.
pub fn argsort_rows_into<T: Ordered>(
    x: &[T],
    rows: usize,
    descending: bool,
    out: &mut [i64],
) -> Result<()> {
    if out.len() != x.len() {
        return Err(Error::Value(format!(
            "out has {} elements, x {}",
            out.len(),
            x.len()
        )));
    }
    let n = row_len(x.len(), rows)?;
    if i64::try_from(n).is_err() {
        return Err(Error::Value("row too long for int64 indices".into()));
    }
    if n == 0 {
        return Ok(());
    }
    for (r, o) in x.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        for (i, v) in o.iter_mut().enumerate() {
            *v = i as i64;
        }
        o.sort_by(|a, b| {
            let c: Ordering = cmp(r[*a as usize], r[*b as usize]);
            if descending { c.reverse() } else { c }
        });
    }
    Ok(())
}
