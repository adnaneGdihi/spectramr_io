//! `PreSplit`: the data ships the validation and test records; nothing is computed.
//!
//! Records are assigned by a `split_hint` column, by subject, by id (the record's file name) or
//! by index.
//! Train is the rest. Every listed id must exist and no record may be listed twice or in both
//! val and test. The three sides must then share no identity: a subject (any identity that is
//! not a bare file) or a file in two sides is a leak and raises, as `split_leakage` reports it.

use super::super::core::error::{Error, Result};
use super::Partition;
use super::identity::{Columns, SPLIT_HINT, resolve_all};
use std::collections::{HashMap, HashSet};

pub enum Pick<'a> {
    Hints,
    Ids {
        val: &'a [&'a str],
        test: &'a [&'a str],
    },
    /// Every record of a listed subject (`split.type: subjects`).
    Subjects {
        val: &'a [&'a str],
        test: &'a [&'a str],
    },
    Indices {
        val: &'a [usize],
        test: &'a [usize],
    },
}

const SIDES: [&str; 3] = ["train", "validation", "test"];

fn assign(side: &mut [u8], i: usize, to: u8, what: &str) -> Result<()> {
    if side[i] != 0 {
        return Err(Error::Value(format!(
            "{what} is listed more than once or in both the val and test lists"
        )));
    }
    side[i] = to;
    Ok(())
}

fn sides_of(cols: &Columns<'_>, n: usize, pick: &Pick<'_>) -> Result<Vec<u8>> {
    let mut side = vec![0u8; n];
    match pick {
        Pick::Hints => {
            let hints = cols.need(SPLIT_HINT, "pre_split by hints")?;
            for (i, h) in hints.iter().enumerate() {
                side[i] = match *h {
                    Some("train") => 0,
                    Some("val") => 1,
                    Some("test") => 2,
                    other => {
                        return Err(Error::Value(format!(
                            "record {i} has split_hint {other:?}; expected 'train', 'val' or 'test'"
                        )));
                    }
                };
            }
        }
        Pick::Ids { val, test } => {
            let mut at: HashMap<&str, Vec<usize>> = HashMap::with_capacity(n);
            for i in 0..n {
                if let Some(f) = cols.row(i).file() {
                    at.entry(f).or_default().push(i);
                }
            }
            for (ids, to) in [(val, 1u8), (test, 2)] {
                for id in ids.iter() {
                    let hit = at.get(id).ok_or_else(|| {
                        Error::Value(format!("pre_split id {id:?} names no record"))
                    })?;
                    for &i in hit {
                        assign(&mut side, i, to, &format!("pre_split id {id:?}"))?;
                    }
                }
            }
        }
        Pick::Subjects { val, test } => {
            let who = resolve_all(cols)?;
            let present: HashSet<&str> = who.iter().map(|w| w.0).collect();
            for (field, ids) in [("val", val), ("test", test)] {
                if let Some(id) = ids.iter().find(|id| !present.contains(*id)) {
                    return Err(Error::Value(format!(
                        "pre_split {field} subject {id:?} names no record"
                    )));
                }
            }
            let (in_val, in_test): (HashSet<&str>, HashSet<&str>) = (
                val.iter().copied().collect(),
                test.iter().copied().collect(),
            );
            for (i, (id, _)) in who.iter().enumerate() {
                match (in_val.contains(id), in_test.contains(id)) {
                    (true, true) => {
                        return Err(Error::Value(format!(
                            "subject {id:?} is listed as both a val and a test subject"
                        )));
                    }
                    (true, false) => side[i] = 1,
                    (false, true) => side[i] = 2,
                    _ => {}
                }
            }
        }
        Pick::Indices { val, test } => {
            for (ids, to) in [(val, 1u8), (test, 2)] {
                for &i in ids.iter() {
                    if i >= n {
                        return Err(Error::Value(format!(
                            "pre_split index {i} is out of range for {n} records"
                        )));
                    }
                    assign(&mut side, i, to, &format!("pre_split index {i}"))?;
                }
            }
        }
    }
    Ok(side)
}

/// Raises when one subject or one file sits in two sides.
fn no_leak(cols: &Columns<'_>, side: &[u8]) -> Result<()> {
    let who = resolve_all(cols)?;
    // (kind, key) -> bit set of the sides it appears in; kind 0 subject, 1 file identity, 2 file field.
    let mut seen: HashMap<(u8, &str), u8> = HashMap::with_capacity(side.len());
    for (i, &(id, source)) in who.iter().enumerate() {
        let bit = 1u8 << side[i];
        let kind = u8::from(source == super::identity::Source::File);
        *seen.entry((kind, id)).or_default() |= bit;
        if let Some(f) = cols.row(i).file() {
            *seen.entry((2, f)).or_default() |= bit;
        }
    }
    for kind in 0..3u8 {
        let mut shared: Vec<(&str, u8)> = seen
            .iter()
            .filter(|((k, _), m)| *k == kind && m.count_ones() > 1)
            .map(|((_, id), m)| (*id, *m))
            .collect();
        if let Some(&(_, mask)) = shared.iter().min() {
            shared.sort_unstable();
            let pair: Vec<&str> = (0..3)
                .filter(|s| mask >> s & 1 == 1)
                .map(|s| SIDES[s])
                .collect();
            let sample: Vec<&str> = shared.iter().take(5).map(|(id, _)| *id).collect();
            let what = ["subject", "file identity", "file path"][kind as usize];
            return Err(Error::Value(format!(
                "{} {what}(s) appear in more than one split ({} and {}), e.g. {sample:?}: that \
                 is {} leakage",
                shared.len(),
                pair[0],
                pair[1],
                if kind == 0 {
                    "patient-level"
                } else {
                    "file-level"
                }
            )));
        }
    }
    Ok(())
}

pub fn pre_split(cols: &Columns<'_>, pick: &Pick<'_>) -> Result<Partition> {
    let n = cols.rows_required()?;
    let side = sides_of(cols, n, pick)?;
    no_leak(cols, &side)?;
    Ok(Partition::sweep(&side))
}
