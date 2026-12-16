//! `LeaveOneOut`: hold one site, subject or contrast out and split the rest.
//!
//! Role `Val` is the old `loso` / `loso_subject` semantics: the held-out records are the
//! validation side, `test_values` form the test side, train is the rest (within `train_values`
//! when given), and nothing is shuffled. Role `Test` makes the held-out records the test side
//! and splits the rest into train and val by the seeded identity-group shuffle of `partition`.
//! The site axis with role `Val` is `site::site_arm`, whose exact quirks the old Python owner
//! defines. A contrast pair is held out when its input OR its target is a held-out contrast.

use super::super::core::error::{Error, Result};
use super::Partition;
use super::identity::{Columns, INPUT_CONTRAST, SITE, Source, TARGET_CONTRAST, resolve_all};
use super::partition::partition;
use super::site::{Require, site_arm};
use std::collections::HashSet;

/// A record outside `train_values` joins no side.
const DROPPED: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Site,
    Subject,
    Contrast,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    Val,
    Test,
}

pub enum HeldOut<'a> {
    Values(&'a [&'a str]),
    /// The `k`-th of the sorted distinct subjects (`loso_fold`).
    Fold(usize),
}

pub struct LeaveOneOut<'a> {
    pub axis: Axis,
    pub held_out: HeldOut<'a>,
    pub role: Role,
    pub test_values: &'a [&'a str],
    pub train_values: &'a [&'a str],
    pub val_fraction: f64,
    pub require: Require,
    pub allow_unpaired: bool,
}

/// Per record: the one value of a site or subject, or the (input, target) pair of a contrast.
struct Values<'a> {
    one: Vec<&'a str>,
    target: Vec<&'a str>,
}

impl Values<'_> {
    fn hits(&self, i: usize, set: &HashSet<&str>) -> bool {
        set.contains(self.one[i]) || self.target.get(i).is_some_and(|t| set.contains(t))
    }
}

/// Every entry non-empty, or the first absent one named.
fn filled<'a>(col: &[Option<&'a str>], what: &str) -> Result<Vec<&'a str>> {
    let at = |(i, v): (usize, &Option<&'a str>)| {
        v.filter(|s| !s.is_empty())
            .ok_or_else(|| Error::Value(format!("record {i} has no {what}")))
    };
    col.iter().enumerate().map(at).collect()
}

fn values<'a>(cols: &Columns<'a>, l: &LeaveOneOut<'_>) -> Result<Values<'a>> {
    Ok(match l.axis {
        Axis::Site => Values {
            one: filled(cols.need(SITE, "a site split")?, "site")?,
            target: vec![],
        },
        Axis::Subject => {
            let who = resolve_all(cols)?;
            if let Some(i) = who.iter().position(|w| w.1 == Source::File) {
                return Err(Error::Value(format!(
                    "record {i} carries no subject id: a leave-one-subject-out split cannot keep \
                     its repeat scans together; name the sub-* directory or give a subject field"
                )));
            }
            Values {
                one: who.into_iter().map(|w| w.0).collect(),
                target: vec![],
            }
        }
        Axis::Contrast => {
            let one = filled(
                cols.need(INPUT_CONTRAST, "a contrast split")?,
                "input contrast",
            )?;
            let unpaired =
                "target contrast (set allow_unpaired to hold out by input contrast only)";
            let target = match (cols.column(TARGET_CONTRAST), l.allow_unpaired) {
                (Some(c), true) => c.iter().map(|t| t.unwrap_or("")).collect(),
                (Some(c), false) => filled(c, unpaired)?,
                (None, true) => vec![],
                (None, false) => {
                    return Err(Error::Value(format!(
                        "a contrast split needs the {unpaired}"
                    )));
                }
            };
            Values { one, target }
        }
    })
}

fn known<'a>(
    what: &str,
    asked: &[&'a str],
    present: &HashSet<&'a str>,
) -> Result<HashSet<&'a str>> {
    if let Some(v) = asked.iter().find(|v| !present.contains(*v)) {
        let mut have: Vec<&str> = present.iter().copied().collect();
        have.sort_unstable();
        return Err(Error::Value(format!(
            "{what} {v:?} is not among the values present: {have:?}"
        )));
    }
    Ok(asked.iter().copied().collect())
}

pub fn leave_one_out(cols: &Columns<'_>, l: &LeaveOneOut<'_>, seed: u64) -> Result<Partition> {
    let n = cols.rows_required()?;
    let vals = values(cols, l)?;
    if l.axis == Axis::Site && l.role == Role::Val {
        let HeldOut::Values(held) = l.held_out else {
            return Err(Error::Value(
                "a site split holds out site values, not a fold".into(),
            ));
        };
        return site_arm(&vals.one, held, l.train_values, l.test_values, l.require);
    }
    let present: HashSet<&str> = vals
        .one
        .iter()
        .chain(&vals.target)
        .copied()
        .filter(|s| !s.is_empty())
        .collect();
    let held_values: Vec<&str> = match l.held_out {
        HeldOut::Values([]) => {
            return Err(Error::Value("held_out names no value".into()));
        }
        HeldOut::Values(v) => v.to_vec(),
        HeldOut::Fold(k) => {
            let mut subjects: Vec<&str> = present.iter().copied().collect();
            subjects.sort_unstable();
            let pick = subjects.get(k).copied().filter(|_| l.axis == Axis::Subject);
            vec![pick.ok_or_else(|| {
                Error::Value(format!(
                    "fold {k} needs the subject axis and at most {} subjects (folds are 0..{})",
                    subjects.len(),
                    subjects.len().saturating_sub(1)
                ))
            })?]
        }
    };
    let held = known("held_out", &held_values, &present)?;
    let test = known("test_values", l.test_values, &present)?;
    let keep = known("train_values", l.train_values, &present)?;
    if l.role == Role::Test && !test.is_empty() {
        return Err(Error::Value(
            "test_values are read only with role 'val'; with role 'test' the held-out values \
             are the test side"
                .into(),
        ));
    }
    if let Some(v) = held.intersection(&test).next() {
        return Err(Error::Value(format!(
            "{v:?} is both held out and a test value"
        )));
    }
    let in_keep = |i: usize| keep.is_empty() || vals.hits(i, &keep);
    let mut side = vec![0u8; n];
    let mut rest = Vec::new();
    for (i, slot) in side.iter_mut().enumerate() {
        if vals.hits(i, &held) {
            *slot = if l.role == Role::Val { 1 } else { 2 };
        } else if vals.hits(i, &test) {
            *slot = 2;
        } else if in_keep(i) {
            rest.push(i);
        } else {
            *slot = DROPPED;
        }
    }
    if rest.is_empty() {
        return Err(Error::Value(
            "leave-one-out leaves the training split empty".into(),
        ));
    }
    if l.role == Role::Test && l.val_fraction > 0.0 {
        let groups: Option<Vec<&str>> = if l.axis == Axis::Subject {
            Some(rest.iter().map(|&i| vals.one[i]).collect())
        } else {
            let any_identity = (0..9).any(|s| cols.column(s).is_some());
            any_identity
                .then(|| resolve_all(cols))
                .transpose()?
                .map(|w| rest.iter().map(|&i| w[i].0).collect())
        };
        let p = partition(rest.len(), groups.as_deref(), l.val_fraction, 0.0, seed)?;
        for &j in &p.val {
            side[rest[j]] = 1;
        }
    }
    Ok(Partition::sweep(&side))
}
