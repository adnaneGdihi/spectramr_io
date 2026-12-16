//! `few_shot.select_few_shot`'s draw: the prefix of a seeded CPython shuffle of the sorted
//! unique subject ids, so the 1-subject set lies inside the 5-subject set for one seed.
//!
//! The caller resolves each record's identity and keeps the records of the returned subjects.
//! The seed is the full 64 bits of the `SeedPlan`'s, with no truncation and no default.

use super::super::core::error::{Error, Result};
use super::super::rng::pyrandom::shuffled_range;

/// The `n` subjects kept from `ids`, sorted. Duplicate ids count once.
pub fn few_shot_subjects<'a>(ids: &[&'a str], n: i64, seed: u64) -> Result<Vec<&'a str>> {
    let mut uniq = ids.to_vec();
    uniq.sort_unstable();
    uniq.dedup();
    if n < 1 || n as u64 > uniq.len() as u64 {
        return Err(Error::Value(format!(
            "few_shot num_subjects={n} must lie in [1, {}]: the train split holds {} subject(s) \
             after test sites are dropped.",
            uniq.len(),
            uniq.len()
        )));
    }
    let mut chosen: Vec<&str> = shuffled_range(uniq.len(), seed)[..n as usize]
        .iter()
        .map(|&i| uniq[i])
        .collect();
    chosen.sort_unstable();
    Ok(chosen)
}
