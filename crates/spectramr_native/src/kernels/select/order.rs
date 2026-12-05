//! The element order every selection uses, and order statistics on a scratch copy.
//!
//! Order: NaN after every number (torch's `sort`/`kthvalue`/`topk` and NumPy's `sort`/`partition`
//! both place NaN last), `-0.0 == 0.0` (both libraries compare with `<`). Not `total_cmp`, which
//! puts `-0.0` before `0.0` and negative-signed NaNs first.

use super::super::super::core::error::{Error, Result};
use std::cmp::Ordering;

/// An element the selection kernels accept: the float and integer dtypes of the owners.
/// `key` is unsigned, `KEY_BITS` wide and ordered as [`cmp`] (equal keys for the two zeros and
/// for every NaN, above `+inf`).
pub trait Ordered: Copy + PartialOrd + Send + Sync + 'static {
    const KEY_BITS: u32;
    fn is_nan(self) -> bool;
    fn key(self) -> u64;
}

macro_rules! int_elem {
    ($($t:ty => $u:ty, $flip:expr),*) => {$(impl Ordered for $t {
        const KEY_BITS: u32 = <$t>::BITS;
        #[inline]
        fn is_nan(self) -> bool { false }
        #[inline]
        fn key(self) -> u64 { u64::from((self as $u) ^ $flip) }
    })*};
}
int_elem!(i8 => u8, 1 << 7, i16 => u16, 1 << 15, i32 => u32, 1 << 31, i64 => u64, 1 << 63,
    u8 => u8, 0, u16 => u16, 0, u32 => u32, 0, u64 => u64, 0);

macro_rules! float_elem {
    ($($t:ty => $u:ty),*) => {$(impl Ordered for $t {
        const KEY_BITS: u32 = <$u>::BITS;
        #[inline]
        fn is_nan(self) -> bool { <$t>::is_nan(self) }
        #[inline]
        fn key(self) -> u64 {
            const SIGN: $u = 1 << (<$u>::BITS - 1);
            if self.is_nan() {
                return u64::from(<$u>::MAX);
            }
            let b = if self == 0.0 { 0 } else { self.to_bits() };
            u64::from(if b & SIGN != 0 { !b } else { b | SIGN })
        }
    })*};
}
float_elem!(f32 => u32, f64 => u64);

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
/// Radix select on [`Ordered::key`]: an 11-bit histogram of the highest key bits, then each rank's
/// bucket is moved to the front of what is left and searched on the next 11 bits; parts of at
/// most 4096 elements go to [`select_at`]. O(n) per level for the buckets holding ranks, and the
/// values are exact, so the result does not depend on the method.
pub fn stats_at<T: Ordered>(buf: &mut [T], ranks: &[usize], out: &mut [T]) {
    radix_at(buf, ranks, out, T::KEY_BITS);
}

/// [`stats_at`] without reordering `x`: a 16-bit histogram of `x`'s keys, then only the elements
/// of the buckets holding ranks are copied and searched. Peak memory: those buckets.
pub fn stats_of<T: Ordered>(x: &[T], ranks: &[usize], out: &mut [T]) {
    let bits = T::KEY_BITS.min(16);
    let shift = T::KEY_BITS - bits;
    if x.len() <= 4096 || x.len() > u32::MAX as usize || ranks.len() >= u16::MAX as usize {
        return stats_at(&mut x.to_vec(), ranks, out);
    }
    let bucket = |v: T| (v.key() >> shift) as usize;
    let mut first = vec![0u32; 1 << bits];
    for &v in x {
        first[bucket(v)] += 1;
    }
    let count = first.clone();
    let mut acc = 0;
    for f in first.iter_mut() {
        (*f, acc) = (acc, acc + *f);
    }
    // The buckets holding ranks, each with its candidates and the slice of `ranks` it answers.
    let mut slot = vec![u16::MAX; 1 << bits];
    let mut groups: Vec<(usize, Vec<T>, usize, usize)> = Vec::new();
    let mut i = 0;
    while i < ranks.len() {
        let b = first.partition_point(|&f| f as usize <= ranks[i]) - 1;
        let end = (first[b] + count[b]) as usize;
        let j = i + ranks[i..].partition_point(|&r| r < end);
        slot[b] = groups.len() as u16;
        groups.push((b, Vec::with_capacity(count[b] as usize), i, j));
        i = j;
    }
    for &v in x {
        let s = slot[bucket(v)];
        if s != u16::MAX {
            groups[s as usize].1.push(v);
        }
    }
    for (b, mut cand, i, j) in groups {
        let local: Vec<usize> = ranks[i..j].iter().map(|r| r - first[b] as usize).collect();
        radix_at(&mut cand, &local, &mut out[i..j], shift);
    }
}

const RADIX: u32 = 11;

fn radix_at<T: Ordered>(buf: &mut [T], ranks: &[usize], out: &mut [T], bits: u32) {
    if bits == 0 {
        // Every key is equal: any element is the statistic.
        out.fill(buf[0]);
        return;
    }
    if buf.len() <= 4096 {
        return select_at(buf, ranks, out);
    }
    let shift = bits.saturating_sub(RADIX);
    let mask = (1u64 << (bits - shift)) - 1;
    let bucket = |v: T| ((v.key() >> shift) & mask) as usize;
    let mut first = vec![0usize; 1 << (bits - shift)];
    for &v in buf.iter() {
        first[bucket(v)] += 1;
    }
    let count = first.clone();
    let mut acc = 0;
    for f in first.iter_mut() {
        (*f, acc) = (acc, acc + *f);
    }
    let (mut tail, mut i) = (0usize, 0usize);
    while i < ranks.len() {
        let b = first.partition_point(|&f| f <= ranks[i]) - 1;
        let j = i + ranks[i..].partition_point(|&r| r < first[b] + count[b]);
        let mut end = tail + count[b];
        if count[b] < buf.len() - tail {
            end = tail;
            for k in tail..buf.len() {
                if bucket(buf[k]) == b {
                    buf.swap(end, k);
                    end += 1;
                }
            }
        }
        let local: Vec<usize> = ranks[i..j].iter().map(|r| r - first[b]).collect();
        radix_at(&mut buf[tail..end], &local, &mut out[i..j], shift);
        (tail, i) = (end, j);
    }
}

/// [`stats_at`] by selection: each rank on the part above the previous one
/// (`select_nth_unstable_by`), a rank at the start of that part by a minimum scan, the last
/// index by a maximum scan.
fn select_at<T: Ordered>(buf: &mut [T], ranks: &[usize], out: &mut [T]) {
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
