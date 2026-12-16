//! `partition`: the seeded split of an unsplit record table into train, val and test.
//!
//! Rule: shuffle the record indices with `random.Random(seed).shuffle` (`rng::pyrandom`), bucket
//! by identity in first-seen order of the shuffled list when `group_by_identity`, carve test
//! from the tail first and val from the remainder (`split_index_three_way_grouped`), then return
//! each side's indices sorted ascending in the original record order, so a dataset built from
//! them is order-stable. With `seed` = gan_mri's split root this is `random.Random(seed)
//! .shuffle(files)` followed by `resolve_split`, as the `npy_slice` route runs it.
//!
//! The seed is an input computed by the caller's `SeedPlan` and has no default. Pre-split and
//! leave-one-out strategies are separate producers of the same [`Partition`]; this function
//! stays a plain function of `(records, spec)`.

use super::super::core::error::{Error, Result};
use super::super::rng::pyrandom::shuffled_range;
use super::identity::{Record, Source, resolve_all};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug)]
pub struct Spec {
    pub val_fraction: f64,
    pub test_fraction: f64,
    pub group_by_identity: bool,
    pub seed: u64,
}

/// Original-order indices per side; `identity_sources` is per record when grouped, else empty.
#[derive(Debug, PartialEq, Eq)]
pub struct Partition {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
    pub identity_sources: Vec<Source>,
}

/// `round(n * frac)` as Python rounds (ties to even), at least 1.
fn rounded(n: usize, frac: f64) -> usize {
    ((n as f64 * frac).round_ties_even() as usize).max(1)
}

/// `split_index`: `(n_train, n_val)`, the last `n_val` of `n` held out.
fn two_way(n: usize, frac: f64) -> Result<(usize, usize)> {
    if n == 0 {
        return Ok((0, 0));
    }
    if frac <= 0.0 {
        return Ok((n, 0));
    }
    if n == 1 {
        return Err(Error::Value(format!(
            "Cannot form a non-overlapping train/val split from a single file with \
             validation_split={frac}: reusing it for both leaks validation into training, and \
             holding it out empties the training set. Provide >= 2 files, or set \
             validation_split: 0 for an explicit train-only run."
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
            "Cannot form a non-overlapping split of {n} item(s) with validation_split={val} and \
             test_split={test}: at least {minimum} are needed. Provide more data, or set \
             test_split: 0 for a run with no held-out test set."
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

/// Buckets of record indices by identity, in first-seen order of `order`.
fn buckets(order: &[usize], who: &[(String, Source)]) -> Vec<Vec<usize>> {
    let mut at: HashMap<&str, usize> = HashMap::new();
    let mut groups: Vec<Vec<usize>> = Vec::new();
    for &i in order {
        let g = *at.entry(who[i].0.as_str()).or_insert_with(|| {
            groups.push(Vec::new());
            groups.len() - 1
        });
        groups[g].push(i);
    }
    groups
}

pub fn partition(records: &[Record], spec: &Spec) -> Result<Partition> {
    finite("val_fraction", spec.val_fraction)?;
    finite("test_fraction", spec.test_fraction)?;
    let order = shuffled_range(records.len(), spec.seed);
    let (units, sources): (Vec<Vec<usize>>, Vec<Source>) = if spec.group_by_identity {
        let who = resolve_all(records)?;
        let units = buckets(&order, &who);
        (units, who.into_iter().map(|(_, s)| s).collect())
    } else {
        (order.into_iter().map(|i| vec![i]).collect(), Vec::new())
    };
    let (n_train, n_val, _) = three_way(units.len(), spec.val_fraction, spec.test_fraction)?;
    let side = |range: std::ops::Range<usize>| {
        let mut v: Vec<usize> = units[range].iter().flatten().copied().collect();
        v.sort_unstable();
        v
    };
    Ok(Partition {
        train: side(0..n_train),
        val: side(n_train..n_train + n_val),
        test: side(n_train + n_val..units.len()),
        identity_sources: sources,
    })
}
