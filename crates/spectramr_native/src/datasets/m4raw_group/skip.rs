//! `M4RawRepetitionDataset.__getitem__` on a substituting split (`substitute_unreadable_groups`):
//! a group the source skips (`repetitions::skip`) is noted and the probe moves on to the next group.

use super::super::super::core::error::{Error, Result};
use super::super::index::{Entry, Index};

/// The owner's retry bound in `__getitem__` on a substituting split.
const RETRIES: usize = 5;

/// `retry_step`: how far the probe moves to leave a skipped entry's group (its slice count for a
/// slice entry, one for a group entry).
pub(super) fn retry_step(index: &Index, e: &Entry) -> usize {
    match e.slice {
        None => 1,
        // The owner's `num_slices`: the records of this entry's files (`group` is the patient).
        Some(_) => index
            .entries
            .iter()
            .filter(|x| x.path == e.path)
            .count()
            .max(1),
    }
}

/// `__getitem__` of a substituting split: a skipped group is noted and the probe moves on, at
/// most `RETRIES` groups; the served item carries the notes first. Every group skipped raises the
/// owner's systemic-failure error.
pub(super) fn substitute<T>(
    index: &Index,
    i: usize,
    get: impl Fn(usize) -> Result<T>,
    served: impl FnOnce(T, Vec<String>) -> T,
) -> Result<T> {
    let n = index.len();
    let attempts = RETRIES.min(n);
    let mut probe = i;
    let mut notes = Vec::new();
    for attempt in 0..attempts {
        let p = probe % n;
        match get(p) {
            Ok(item) => return Ok(served(item, notes)),
            Err(Error::Skip(why)) => {
                notes.push(format!(
                    "[M4Raw] Skipping idx={p} (attempt {}/{attempts}): {why}",
                    attempt + 1
                ));
                probe += retry_step(index, index.entry(p)?);
            }
            Err(e) => return Err(e),
        }
    }
    Err(Error::Runtime(format!(
        "[M4Raw] All {attempts} retries exhausted for idx={i}: every probed repetition group \
         raised _SkipSampleError. This is a systemic data-loading failure (check data.data_root \
         resolves on this host, the manifest is present, and the k-space files are readable) — \
         refusing to substitute a zero-filled sample and train on garbage."
    )))
}
