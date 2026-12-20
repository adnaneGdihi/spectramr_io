//! `few_shot.select_few_shot`'s draw: the prefix of a seeded CPython shuffle of the sorted
//! unique subject ids, so the 1-subject set lies inside the 5-subject set for one seed.
//!
//! The caller resolves identities and keeps the records of the returned subjects. The seed is
//! the full 64 bits of the `SeedPlan`'s, with no truncation and no default.

use super::super::core::error::{Error, Result};
use super::super::rng::pyrandom::shuffled_range;

/// The `n` identity codes kept from `codes`, whose names are `names[code]`; sorted by name.
pub(super) fn few_shot_codes(
    codes: impl Iterator<Item = u32>,
    names: &[&str],
    n: i64,
    seed: u64,
) -> Result<Vec<u32>> {
    let mut present = vec![false; names.len()];
    codes.for_each(|c| present[c as usize] = true);
    let mut uniq: Vec<u32> = (0..names.len() as u32)
        .filter(|&c| present[c as usize])
        .collect();
    uniq.sort_unstable_by_key(|&c| names[c as usize]);
    if n < 1 || n as u64 > uniq.len() as u64 {
        return Err(Error::Value(format!(
            "few_shot num_subjects={n} must lie in [1, {}]: the train split holds {} subject(s) \
             after test sites are dropped.",
            uniq.len(),
            uniq.len()
        )));
    }
    let mut chosen: Vec<u32> = shuffled_range(uniq.len(), seed)[..n as usize]
        .iter()
        .map(|&i| uniq[i])
        .collect();
    chosen.sort_unstable_by_key(|&c| names[c as usize]);
    Ok(chosen)
}

/// The same draw over id strings, sorted by name.
#[cfg(any(test, feature = "parity"))]
pub fn few_shot_subjects<'a>(ids: &[&'a str], n: i64, seed: u64) -> Result<Vec<&'a str>> {
    let interned = super::identity::intern(ids.iter().copied())?;
    let chosen = few_shot_codes(interned.codes.iter().copied(), &interned.names, n, seed)?;
    Ok(chosen
        .into_iter()
        .map(|c| interned.names[c as usize])
        .collect())
}
