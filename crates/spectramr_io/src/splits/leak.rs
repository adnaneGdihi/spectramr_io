//! The postcondition of every strategy: no subject and no file sits in two sides.
//!
//! The rule is `split_leakage_core._overlap_report` (subject first, then file). A strategy
//! declares what it exempts: a flat random split shuffles records, a contrast hold-out keeps
//! every subject in every side by design, and a strategy that is disjoint by construction skips
//! the check it cannot fail.

use super::super::core::error::{Error, Result};
use super::super::core::fxhash::FxMap;
use super::identity::{Columns, Interned};
use super::side::Side;

/// Which overlaps `split` checks for a strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Check {
    pub subject: bool,
    pub file: bool,
}

const SAMPLE: usize = 5;

fn bit(s: Side) -> u8 {
    1 << (s as u8)
}

fn report(kind: &str, leak: &str, shared: &[(&str, u8)]) -> Error {
    let mut sample: Vec<&str> = shared.iter().map(|s| s.0).collect();
    sample.sort_unstable();
    sample.truncate(SAMPLE);
    let sides: Vec<&str> = [Side::Train, Side::Val, Side::Test]
        .into_iter()
        .filter(|&s| bit(s) & shared[0].1 != 0)
        .map(Side::label)
        .collect();
    Error::Value(format!(
        "{} {kind}(s) appear in more than one split ({}), e.g. {sample:?}: that is {leak} leakage",
        shared.len(),
        sides.join(" and ")
    ))
}

/// Raises when a checked overlap exists. `ids` is needed for a subject check.
pub(super) fn disjoint(
    check: Check,
    sides: &[Side],
    ids: Option<&Interned<'_>>,
    cols: &Columns<'_>,
) -> Result<()> {
    if check.subject
        && let Some(ids) = ids
    {
        let mut seen = vec![0u8; ids.names.len()];
        for (&c, &s) in ids.codes.iter().zip(sides) {
            if s != Side::Dropped {
                seen[c as usize] |= bit(s);
            }
        }
        let shared: Vec<(&str, u8)> = seen
            .iter()
            .enumerate()
            .filter(|(_, m)| m.count_ones() > 1)
            .map(|(c, &m)| (ids.names[c], m))
            .collect();
        if !shared.is_empty() {
            return Err(report("subject", "patient-level", &shared));
        }
    }
    if check.file {
        let mut seen: FxMap<&str, u8> = FxMap::default();
        for (i, &s) in sides.iter().enumerate() {
            if let (Some(f), true) = (cols.row(i).file(), s != Side::Dropped) {
                *seen.entry(f).or_default() |= bit(s);
            }
        }
        let shared: Vec<(&str, u8)> = seen
            .into_iter()
            .filter(|(_, m)| m.count_ones() > 1)
            .collect();
        if !shared.is_empty() {
            return Err(report("file path", "file-level", &shared));
        }
    }
    Ok(())
}
