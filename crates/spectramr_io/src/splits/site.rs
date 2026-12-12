//! `site_split.partition_by_site` + `validate_test_sites` + `drop_test_sites` on resolved sites.
//!
//! Inputs are the strings `site_resolver.record_site` and `normalise_sites` produce: stripped
//! and case-folded. Folding stays with Python (`str.casefold` has no std equivalent); an
//! unfolded string is refused instead of silently never matching.

use super::super::core::error::{Error, Result};
use std::collections::HashSet;

/// Record indices of the three splits. `test` is train's dropped records, then val's.
#[derive(Debug, PartialEq, Eq)]
pub struct SiteSplit {
    pub train: Vec<usize>,
    pub val: Vec<usize>,
    pub test: Vec<usize>,
}

/// Which partition checks apply (`require_holdout_match`, `require_train_sites_match`).
#[derive(Clone, Copy)]
pub struct Require {
    pub holdout_match: bool,
    pub train_sites_match: bool,
}

fn folded<'a>(field: &str, values: &'a [String]) -> Result<HashSet<&'a str>> {
    let mut set = HashSet::new();
    for v in values {
        if v.is_empty() {
            continue;
        }
        if v.trim() != v || v.chars().any(char::is_uppercase) {
            return Err(Error::Value(format!(
                "{field} entry {v:?} is not stripped and case-folded; fold it with str.casefold first"
            )));
        }
        set.insert(v.as_str());
    }
    Ok(set)
}

fn sorted(set: impl IntoIterator<Item = String>) -> Vec<String> {
    let mut v: Vec<String> = set.into_iter().collect();
    v.sort();
    v
}

fn absent<'a>(wanted: &HashSet<&'a str>, present: &HashSet<&str>) -> Vec<String> {
    sorted(
        wanted
            .iter()
            .filter(|s| !present.contains(*s))
            .map(|s| s.to_string()),
    )
}

/// Leave-one-site-out `(train, val)`, then the `test_sites` drop, as indices into `sites`.
///
/// `val` holds the records at a holdout site; without one, those at a `train_sites` entry,
/// else all. `train` holds the records not at a holdout site, within `train_sites` when given.
/// Errors, in Python's order: a test site also held out or trained on; a holdout site or a
/// `train_sites` entry that matches no record; a test site that matches no train or val record.
pub fn split_by_site(
    sites: &[String],
    holdout: &[String],
    train_sites: &[String],
    test_sites: &[String],
    require: Require,
) -> Result<SiteSplit> {
    let held = folded("holdout_site", holdout)?;
    let keep = folded("train_sites", train_sites)?;
    let test = folded("test_sites", test_sites)?;
    if let Some(i) = sites.iter().position(String::is_empty) {
        return Err(Error::Value(format!("record {i} has no site")));
    }
    let present = folded("record site", sites)?;
    for (field, set) in [("holdout_site", &held), ("train_sites", &keep)] {
        let clash = sorted(test.intersection(set).map(|s| s.to_string()));
        if !clash.is_empty() {
            return Err(Error::Value(format!(
                "data.split.test_sites {clash:?} is also in data.split.{field}: a test site \
                 cannot be validated or trained on."
            )));
        }
    }
    let unmatched = absent(&held, &present);
    if !unmatched.is_empty() && require.holdout_match {
        return Err(Error::Value(format!(
            "holdout_site {unmatched:?} matches no record (sites present: {:?}); the validation \
             split would hold none of it.",
            sorted(present.iter().map(|s| s.to_string()))
        )));
    }
    let missing = absent(&keep, &present);
    if !missing.is_empty() && require.train_sites_match {
        return Err(Error::Value(format!(
            "train_sites {missing:?} matches no record (sites present: {:?}); the entry would \
             silently select nothing.",
            sorted(present.iter().map(|s| s.to_string()))
        )));
    }
    let in_train = |s: &str| !held.contains(s) && (keep.is_empty() || keep.contains(s));
    let in_val = |s: &str| {
        if held.is_empty() {
            keep.is_empty() || keep.contains(s)
        } else {
            held.contains(s)
        }
    };
    let (mut train, mut val) = (Vec::new(), Vec::new());
    let (mut dropped_train, mut dropped_val) = (Vec::new(), Vec::new());
    let mut seen: HashSet<&str> = HashSet::new();
    for (i, s) in sites.iter().enumerate() {
        let s = s.as_str();
        let at_test = test.contains(s);
        if in_train(s) {
            seen.insert(s);
            if at_test {
                dropped_train.push(i)
            } else {
                train.push(i)
            }
        }
        if in_val(s) {
            seen.insert(s);
            if at_test {
                dropped_val.push(i)
            } else {
                val.push(i)
            }
        }
    }
    let unmatched = absent(&test, &seen);
    if !unmatched.is_empty() {
        return Err(Error::Value(format!(
            "data.split.test_sites {unmatched:?} matches no train or validation record (sites \
             present: {:?}); nothing would be held out.",
            sorted(seen.iter().map(|s| s.to_string()))
        )));
    }
    dropped_train.extend(dropped_val);
    Ok(SiteSplit {
        train,
        val,
        test: dropped_train,
    })
}
