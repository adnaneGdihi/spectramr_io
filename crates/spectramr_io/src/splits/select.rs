//! Subject selection after a strategy: the `max_{train,val,test}_subjects` caps
//! (`ManifestLoader._first_subjects`) and the few-shot draw's filter.

use super::partition::first_seen;

/// The entries of `side` (record indices) whose identity is among the first `limit` distinct
/// ones seen along `side`; `codes[i]` is record `i`'s identity code.
pub(super) fn first_subjects(side: &[usize], codes: &[u32], limit: usize) -> Vec<usize> {
    let along: Vec<u32> = side.iter().map(|&i| codes[i]).collect();
    let (rank, _) = first_seen(&along);
    side.iter()
        .zip(rank)
        .filter(|&(_, r)| (r as usize) < limit)
        .map(|(&i, _)| i)
        .collect()
}
