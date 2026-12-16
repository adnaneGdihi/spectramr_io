//! `partition`: the seeded split of `n` records into train, val and test.
//!
//! Rule: the units are the records, or with `groups` the distinct labels (identities) in
//! first-seen record order; the unit list is shuffled with `random.Random(seed).shuffle`
//! (`rng::pyrandom`), test is carved from the tail first and val from the remainder
//! (`split_index_three_way_grouped`), and each side lists its records ascending, in the order of
//! the table, so a dataset built from it is order-stable. Shuffling units rather than records
//! gives every identity the same chance of landing in test or val whatever its record count; it
//! differs on purpose from `npy_slice`, which shuffles records and then groups.
//!
//! The seed is an input computed by the caller's `SeedPlan` and has no default. Resolving the
//! labels is `identity`'s job; pre-split and leave-one-out strategies are separate producers of
//! the same [`Partition`].

use super::super::core::error::{Error, Result};
use super::super::rng::pyrandom::shuffled_range;
use super::Partition;
use std::collections::HashMap;

/// `round(n * frac)` as Python rounds (ties to even), at least 1.
fn rounded(n: usize, frac: f64) -> usize {
    ((n as f64 * frac).round_ties_even() as usize).max(1)
}

/// `split_index` on `n > 0` units: `(n_train, n_val)`, the last `n_val` held out.
fn two_way(n: usize, frac: f64) -> Result<(usize, usize)> {
    if frac <= 0.0 {
        return Ok((n, 0));
    }
    if n == 1 {
        return Err(Error::Value(format!(
            "cannot form a non-overlapping train/val split from a single group or record with \
             val_fraction={frac}: using it for both leaks validation into training, and holding \
             it out empties the training set; provide at least 2, or set val_fraction to 0 for a \
             train-only run"
        )));
    }
    let n_val = rounded(n, frac).min(n - 1);
    Ok((n - n_val, n_val))
}

/// `split_index_three_way`: `(n_train, n_val, n_test)` laid out in that order.
fn three_way(n: usize, val: f64, test: f64) -> Result<(usize, usize, usize)> {
    if n == 0 {
        return Ok((0, 0, 0));
    }
    if test <= 0.0 {
        let (t, v) = two_way(n, val)?;
        return Ok((t, v, 0));
    }
    let minimum = if val > 0.0 { 3 } else { 2 };
    if n < minimum {
        return Err(Error::Value(format!(
            "cannot form a non-overlapping split of {n} group(s) or record(s) with \
             val_fraction={val} and test_fraction={test}: at least {minimum} are needed; provide \
             more data, or set test_fraction to 0 for a run with no held-out test set"
        )));
    }
    let n_test = rounded(n, test).min(n - minimum + 1);
    let (t, v) = two_way(n - n_test, val)?;
    Ok((t, v, n_test))
}

fn finite(name: &str, v: f64) -> Result<()> {
    if v.is_finite() {
        return Ok(());
    }
    Err(Error::Value(format!("{name} must be finite, got {v}")))
}

/// Each record's unit (labels numbered in first-seen order) and the number of units.
fn units(groups: &[&str]) -> Result<(Vec<u32>, usize)> {
    let too_many = || {
        Error::Value(format!(
            "{} records exceed the 2**32 units served",
            groups.len()
        ))
    };
    let mut at: HashMap<&str, u32> = HashMap::with_capacity(groups.len());
    let mut of = Vec::with_capacity(groups.len());
    for &g in groups {
        let next = u32::try_from(at.len()).map_err(|_| too_many())?;
        of.push(*at.entry(g).or_insert(next));
    }
    Ok((of, at.len()))
}

/// The split of `n` records, `groups` giving each record's identity when units are identities.
pub fn partition(
    n: usize,
    groups: Option<&[&str]>,
    val_fraction: f64,
    test_fraction: f64,
    seed: u64,
) -> Result<Partition> {
    finite("val_fraction", val_fraction)?;
    finite("test_fraction", test_fraction)?;
    let (unit_of, n_units) = match groups {
        None => (None, n),
        Some(g) if g.len() == n => units(g).map(|(of, k)| (Some(of), k))?,
        Some(g) => {
            return Err(Error::Value(format!(
                "groups has {} labels for {n} records",
                g.len()
            )));
        }
    };
    let (n_train, n_val, n_test) = three_way(n_units, val_fraction, test_fraction)?;
    // `side[u]`: 0, 1, 2 for train, val, test, by the unit's place in the shuffled list.
    let mut side = vec![0u8; n_units];
    for (place, u) in shuffled_range(n_units, seed).into_iter().enumerate() {
        side[u] = u8::from(place >= n_train) + u8::from(place >= n_train + n_val);
    }
    // One record per unit makes the side sizes known; a grouped side grows as it is swept.
    let cap = |k: usize| if unit_of.is_none() { k } else { 0 };
    let mut out = [
        Vec::with_capacity(cap(n_train)),
        Vec::with_capacity(cap(n_val)),
        Vec::with_capacity(cap(n_test)),
    ];
    for i in 0..n {
        let u = unit_of.as_ref().map_or(i, |of| of[i] as usize);
        out[side[u] as usize].push(i);
    }
    let [train, val, test] = out;
    Ok(Partition { train, val, test })
}
