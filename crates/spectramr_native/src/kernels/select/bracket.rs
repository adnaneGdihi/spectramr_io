//! Order statistics at a few nearby ranks in one read of `x` and no copy of it (Floyd–Rivest):
//! a fixed-stride sample brackets the ranks between two keys `lo <= hi`; one pass counts the
//! elements below `lo` and gathers those in `[lo, hi]` in input order; the ranks are selected among
//! the gathered ones ([`stats_at`]). When the bracket misses (a sample unlike the data) the call
//! falls back to [`stats_of`], so the result is always exact.
//!
//! The pass runs over contiguous runs on scoped threads and the gathered elements are joined in
//! run order, so they form the same sequence, and give the same result, at any thread count.
//! Scratch: the sample (`~n^(2/3)` keys) and the gathered elements (about `5 n^(2/3)` for data the
//! sample represents; at most `n`), plus a 1024-element buffer per thread.

use super::super::super::core::scoped_par;
use super::order::{Ordered, stats_at, stats_of};
use multiversion::multiversion;

/// What [`stats_bracketed`] found.
#[derive(Debug, PartialEq, Eq)]
pub enum Bracket {
    /// The statistics are in `out`.
    Done,
    /// `x` holds a NaN; `out` is untouched.
    Nan,
}

const BLOCK: usize = 1024;

struct Part<T> {
    below: usize,
    nan: bool,
    inside: Vec<T>,
}

// Values, not keys, so it vectorises; `-0.0 == 0.0` are adjacent keys, so `[lo, hi]` stays one run.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn pass<T: Ordered, const LO: bool, const HI: bool>(run: &[T], lo: T, hi: T) -> Part<T> {
    let (mut below, mut nan) = (0usize, false);
    let mut inside = Vec::new();
    let mut buf = [lo; BLOCK];
    for block in run.chunks(BLOCK) {
        let mut k = 0;
        for &v in block {
            nan |= v.is_nan();
            below += usize::from(LO && v < lo);
            buf[k] = v;
            k += usize::from((!LO || v >= lo) && (!HI || v <= hi));
        }
        inside.extend_from_slice(&buf[..k]);
    }
    Part { below, nan, inside }
}

/// The order statistics of `x` at the sorted, distinct `ranks` into `out`, or [`Bracket::Nan`].
pub fn stats_bracketed<T: Ordered>(
    x: &[T],
    ranks: &[usize],
    out: &mut [T],
    threads: usize,
) -> Bracket {
    let n = x.len();
    if n <= 4 * BLOCK || ranks.is_empty() {
        if x.iter().any(|v| v.is_nan()) {
            return Bracket::Nan;
        }
        stats_at(&mut x.to_vec(), ranks, out);
        return Bracket::Done;
    }
    let m = ((n as f64).powf(2.0 / 3.0) as usize).clamp(BLOCK, n);
    let step = n / m;
    let mut sample: Vec<T> = x.iter().step_by(step).take(m).copied().collect();
    let (m, delta) = (
        sample.len(),
        (2.5 * (sample.len() as f64).sqrt()) as usize + 1,
    );
    let (first, last) = (ranks[0], ranks[ranks.len() - 1]);
    let mut at = |p: usize| *sample.select_nth_unstable_by_key(p, |v| v.key()).1;
    let lo = (first * m / n).checked_sub(delta).map(&mut at);
    let hi = Some(last * m / n + delta).filter(|&p| p < m).map(&mut at);
    let bytes = std::mem::size_of_val(x);
    let t = scoped_par::threads_for(bytes, threads);
    let parts = match (lo, hi) {
        (Some(l), Some(h)) => scoped_par::map_runs(x, t, |r| pass::<T, true, true>(r, l, h)),
        (Some(l), None) => scoped_par::map_runs(x, t, |r| pass::<T, true, false>(r, l, l)),
        (None, Some(h)) => scoped_par::map_runs(x, t, |r| pass::<T, false, true>(r, h, h)),
        (None, None) => scoped_par::map_runs(x, t, |r| pass::<T, false, false>(r, x[0], x[0])),
    };
    if parts.iter().any(|p| p.nan) {
        return Bracket::Nan;
    }
    let below: usize = parts.iter().map(|p| p.below).sum();
    let count: usize = parts.iter().map(|p| p.inside.len()).sum();
    if first < below || last >= below + count {
        stats_of(x, ranks, out);
        return Bracket::Done;
    }
    let mut inside = Vec::with_capacity(count);
    for p in parts {
        inside.extend(p.inside);
    }
    let local: Vec<usize> = ranks.iter().map(|r| r - below).collect();
    stats_at(&mut inside, &local, out);
    Bracket::Done
}
