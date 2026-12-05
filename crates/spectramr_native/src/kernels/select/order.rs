//! The element order every selection uses, and order statistics on a scratch copy.
//!
//! Order: NaN after every number (torch's `sort`/`kthvalue`/`topk` and NumPy's `sort`/`partition`
//! both place NaN last), `-0.0 == 0.0` (both libraries compare with `<`). Not `total_cmp`, which
//! puts `-0.0` before `0.0` and negative-signed NaNs first.

use super::super::super::core::error::{Error, Result};
use std::cmp::Ordering;

/// An element the selection kernels accept: the float and integer dtypes of the owners.
pub trait Ordered: Copy + PartialOrd + Send + Sync + 'static {
    fn is_nan(self) -> bool;
}

macro_rules! int_elem {
    ($($t:ty),*) => {$(impl Ordered for $t { #[inline] fn is_nan(self) -> bool { false } })*};
}
int_elem!(i8, i16, i32, i64, u8, u16, u32, u64);

impl Ordered for f32 {
    #[inline]
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
}

impl Ordered for f64 {
    #[inline]
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
}

/// Ascending order with NaN last and the two zeros equal.
#[inline]
pub fn cmp<T: Ordered>(a: T, b: T) -> Ordering {
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.partial_cmp(&b).unwrap_or(Ordering::Equal),
        (true, true) => Ordering::Equal,
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
    }
}

/// Whether any element is NaN.
pub fn any_nan<T: Ordered>(x: &[T]) -> bool {
    x.iter().any(|v| v.is_nan())
}

/// The order statistics of `buf` at the sorted, distinct 0-based `ranks`, reordering `buf`.
///
/// Each rank is selected on the part above the previous one (`select_nth_unstable_by`, O(n)
/// worst case), a rank equal to the start of that part by a minimum scan, the last index by a
/// maximum scan. Total cost O(n * ranks).
pub fn stats_at<T: Ordered>(buf: &mut [T], ranks: &[usize], out: &mut [T]) {
    debug_assert_eq!(ranks.len(), out.len());
    let n = buf.len();
    let mut start = 0usize;
    for (slot, &k) in out.iter_mut().zip(ranks) {
        let part = &mut buf[start..];
        let local = k - start;
        let v = if k + 1 == n {
            *part
                .iter()
                .reduce(|a, b| {
                    if cmp(*b, *a) == Ordering::Greater {
                        b
                    } else {
                        a
                    }
                })
                .unwrap_or(&part[0])
        } else if local == 0 {
            let mut best = 0usize;
            for (i, v) in part.iter().enumerate() {
                if cmp(*v, part[best]) == Ordering::Less {
                    best = i;
                }
            }
            part.swap(0, best);
            part[0]
        } else {
            *part.select_nth_unstable_by(local, |a, b| cmp(*a, *b)).1
        };
        *slot = v;
        start = k + 1;
        if start >= n {
            break;
        }
    }
}

/// The `k`-th smallest (0-based) of `x`, selected on `scratch` (a copy of `x`, `x.len()` long).
pub fn kth<T: Ordered>(x: &[T], k: usize, scratch: &mut [T]) -> Result<T> {
    if k >= x.len() {
        return Err(Error::Value(format!(
            "k = {k} out of range for {} elements",
            x.len()
        )));
    }
    if scratch.len() != x.len() {
        return Err(Error::Value(format!(
            "scratch has {} elements, need {}",
            scratch.len(),
            x.len()
        )));
    }
    scratch.copy_from_slice(x);
    let mut v = [x[0]];
    stats_at(scratch, &[k], &mut v);
    Ok(v[0])
}
