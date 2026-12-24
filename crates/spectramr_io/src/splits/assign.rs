//! `assign`: the one kernel that puts records on a side by the values they carry on one axis.
//!
//! Serves the site, subject and contrast leave-one-out, the subject and file-id pre-splits.
//! A record carries one value, or two on a contrast (input and target). It is held out or a
//! test record when ANY of its values is listed, and a train record when ALL of its values are in
//! `keep` (every record when `keep` is empty); a record that hits both lists raises.

use super::super::core::error::{Error, Result};
use super::super::core::fxhash::FxMap;
use super::Side;

/// The value of a record that has none (a contrast pair without a target).
pub(super) const NONE: u32 = u32::MAX;

/// An axis: per record the code of its value (and of a second one), and the code names.
pub(super) struct AxisCol<'a, 'c> {
    pub codes: &'c [u32],
    pub second: Option<&'c [u32]>,
    pub names: &'c [&'a str],
}

pub(super) struct Lists<'a, 'c> {
    pub val: &'c [&'a str],
    pub test: &'c [&'a str],
    pub keep: &'c [&'a str],
}

const VAL: u8 = 1;
const TEST: u8 = 2;
const KEEP: u8 = 4;

pub(super) fn sorted<S: AsRef<str>>(items: impl IntoIterator<Item = S>) -> Vec<String> {
    let mut v: Vec<String> = items.into_iter().map(|s| s.as_ref().to_owned()).collect();
    v.sort_unstable();
    v
}

/// Marks `list`'s entries on the codes and returns the entries no record carries.
fn mark<'a>(marks: &mut [u8], at: &FxMap<&str, u32>, list: &[&'a str], bit: u8) -> Vec<&'a str> {
    let mut missing = Vec::new();
    for v in list {
        match at.get(v) {
            Some(&c) => marks[c as usize] |= bit,
            None => missing.push(*v),
        }
    }
    missing
}

pub(super) fn assign(
    ax: &AxisCol<'_, '_>,
    lists: &Lists<'_, '_>,
    must_exist: bool,
) -> Result<Vec<Side>> {
    let at: FxMap<&str, u32> = ax
        .names
        .iter()
        .enumerate()
        .map(|(i, &n)| (n, i as u32))
        .collect();
    let mut marks = vec![0u8; ax.names.len()];
    let named = [
        (lists.val, VAL, "held_out"),
        (lists.test, TEST, "test_values"),
        (lists.keep, KEEP, "train_values"),
    ];
    let absent: Vec<String> = named
        .iter()
        .map(|&(l, bit, what)| (what, mark(&mut marks, &at, l, bit)))
        .filter(|(_, m)| !m.is_empty())
        .map(|(what, m)| format!("{what} {:?}", sorted(m)))
        .collect();
    if must_exist && !absent.is_empty() {
        return Err(Error::Value(format!(
            "{} match no record (values present: {:?})",
            absent.join(", "),
            sorted(ax.names)
        )));
    }
    let outside: Vec<&str> = lists
        .test
        .iter()
        .copied()
        .filter(|t| !lists.keep.is_empty() && !lists.keep.contains(t))
        .collect();
    if !outside.is_empty() {
        return Err(Error::Value(format!(
            "test_values {:?} are outside train_values, so they match no train or validation \
             record and nothing would be held out (values present: {:?})",
            sorted(outside),
            sorted(ax.names)
        )));
    }
    for (code, &m) in marks.iter().enumerate() {
        let name = ax.names[code];
        if m & VAL != 0 && m & TEST != 0 {
            return Err(Error::Value(format!(
                "{name:?} is both held out and a test value"
            )));
        }
        if m & TEST != 0 && m & KEEP != 0 {
            return Err(Error::Value(format!(
                "{name:?} is both a test value and a train value: a test value cannot be trained on"
            )));
        }
    }
    let keep_all = !lists.keep.is_empty();
    let of = |i: usize| {
        let first = marks[ax.codes[i] as usize];
        match ax.second.map(|s| s[i]) {
            Some(c) if c != NONE => (first, Some(marks[c as usize])),
            _ => (first, None),
        }
    };
    (0..ax.codes.len())
        .map(|i| {
            let (a, b) = of(i);
            let any = a | b.unwrap_or(0);
            if any & VAL != 0 && any & TEST != 0 {
                return Err(Error::Value(format!(
                    "record {i} hits both the held-out and the test values"
                )));
            }
            Ok(if any & VAL != 0 {
                Side::Val
            } else if any & TEST != 0 {
                Side::Test
            } else if !keep_all || (a & KEEP != 0 && b.is_none_or(|b| b & KEEP != 0)) {
                Side::Train
            } else {
                Side::Dropped
            })
        })
        .collect()
}
