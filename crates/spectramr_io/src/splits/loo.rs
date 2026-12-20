//! `LeaveOneOut`: hold one site, subject or contrast out and split the rest.
//!
//! Where the held-out records go is a [`Dest`]. `HeldToVal` is the old `loso` / `loso_subject`:
//! the held-out records are the validation side, `test_values` the test side, train the rest
//! (within `train_values` when given), nothing shuffled. `HeldToTest` makes the held-out records
//! the test side and splits the rest into train and val with the seeded shuffle of `partition`.
//! Both are `assign` followed, for `HeldToTest`, by `partition` on the remainder.
//! A site leave-one-out without a held-out site is refused; a contrast is held out as test only.

use super::super::core::error::{Error, Result};
use super::assign::{AxisCol, Lists, NONE, assign};
use super::casefold::{keys, views};
use super::identity::{
    Columns, INPUT_CONTRAST, Identities, Interned, SITE, TARGET_CONTRAST, intern,
};
use super::partition::partition;
use super::side::Side;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    Site,
    Subject,
    Contrast,
}

/// Where the held-out records go. Illegal pairs of destinations cannot be written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Dest {
    /// Held out is the validation side.
    HeldToVal,
    /// Held out is the test side; `val_fraction` of the rest, by identity when `group_by_identity`.
    HeldToTest {
        val_fraction: f64,
        group_by_identity: bool,
    },
}

/// The knobs of a leave-one-out that are plain values.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    pub axis: Axis,
    pub dest: Dest,
}

pub enum HeldOut<'a> {
    Values(&'a [&'a str]),
    /// The `k`-th of the sorted distinct subjects (`loso_fold`).
    Fold(usize),
}

pub struct LeaveOneOut<'a> {
    pub knobs: Knobs,
    pub held_out: HeldOut<'a>,
    /// Test values; only with `HeldToVal`.
    pub test_values: &'a [&'a str],
    pub train_values: &'a [&'a str],
}

impl LeaveOneOut<'_> {
    pub fn validate(&self) -> Result<()> {
        let Knobs { axis, dest } = self.knobs;
        match (&self.held_out, axis) {
            (HeldOut::Values([]), Axis::Site) => {
                return Err(Error::Value(
                    "a site leave-one-out needs a held-out site: train_sites without one would \
                     validate on the training sites, so it is refused; name the site to hold out"
                        .into(),
                ));
            }
            (HeldOut::Values([]), _) => {
                return Err(Error::Value("held_out names no value".into()));
            }
            (HeldOut::Fold(_), a) if a != Axis::Subject => {
                return Err(Error::Value(
                    "a fold picks a subject; use held_out for a site or contrast".into(),
                ));
            }
            _ => {}
        }
        match dest {
            Dest::HeldToVal if axis == Axis::Contrast => {
                return Err(Error::Value(
                    "leave-one-contrast-out holds the contrast out as the test side only; a \
                     held-out contrast cannot be the validation side"
                        .into(),
                ));
            }
            Dest::HeldToTest { val_fraction, .. } => {
                if !(0.0..1.0).contains(&val_fraction) {
                    return Err(Error::Value(format!(
                        "val must be a fraction in [0, 1), got {val_fraction}"
                    )));
                }
                if !self.test_values.is_empty() {
                    return Err(Error::Value(
                        "test_values are read only when the held-out value is the validation \
                         side; here the held-out value is the test side"
                            .into(),
                    ));
                }
            }
            Dest::HeldToVal => {}
        }
        Ok(())
    }

    /// The identity column is read by the subject axis and by a grouped remainder.
    pub fn needs_identity(&self) -> bool {
        matches!(
            self.knobs,
            Knobs {
                axis: Axis::Subject,
                ..
            } | Knobs {
                dest: Dest::HeldToTest {
                    group_by_identity: true,
                    ..
                },
                ..
            }
        )
    }
}

/// A site must be stripped and case-folded: folding stays with Python (`str.casefold`).
pub(super) fn folded(field: &str, values: &[&str]) -> Result<()> {
    match values
        .iter()
        .find(|v| v.trim() != **v || v.chars().any(char::is_uppercase))
    {
        Some(v) => Err(Error::Value(format!(
            "{field} entry {v:?} is not stripped and case-folded; fold it with str.casefold first"
        ))),
        None => Ok(()),
    }
}

pub(super) fn filled<'a>(col: &[Option<&'a str>], what: &str) -> Result<Vec<&'a str>> {
    let at = |(i, v): (usize, &Option<&'a str>)| {
        v.filter(|s| !s.is_empty())
            .ok_or_else(|| Error::Value(format!("record {i} has no {what}")))
    };
    col.iter().enumerate().map(at).collect()
}

/// Sides of every record by the axis; `ids` is the interned identity, read by the subject axis.
pub(super) fn run(
    cols: &Columns<'_>,
    ids: Option<&Identities<'_>>,
    l: &LeaveOneOut<'_>,
    seed: u64,
) -> Result<Vec<Side>> {
    let Knobs { axis, dest } = l.knobs;
    let (one, second);
    let identity;
    let ax = match axis {
        Axis::Site => {
            let site = filled(cols.need(SITE, "a site split")?, "site")?;
            folded("record site", &site)?;
            one = intern(site.into_iter())?;
            AxisCol {
                codes: &one.codes,
                second: None,
                names: &one.names,
            }
        }
        Axis::Subject => {
            identity =
                ids.ok_or_else(|| Error::Value("the subject axis needs identities".into()))?;
            if let Some(i) = identity.first_file_only {
                return Err(Error::Value(format!(
                    "record {i} carries no subject id: a subject split cannot keep its repeat \
                     scans together; name the sub-* directory or give a subject field"
                )));
            }
            AxisCol {
                codes: &identity.ids.codes,
                second: None,
                names: &identity.ids.names,
            }
        }
        Axis::Contrast => {
            let input = filled(
                cols.need(INPUT_CONTRAST, "a contrast split")?,
                "input contrast",
            )?;
            let target: Vec<&str> = cols
                .column(TARGET_CONTRAST)
                .map(|c| c.iter().map(|t| t.unwrap_or("")).collect())
                .unwrap_or_default();
            // One code table for both columns; a record without a target carries NONE.
            let n = input.len();
            let both = intern(
                input
                    .iter()
                    .copied()
                    .chain(target.iter().copied().filter(|t| !t.is_empty())),
            )?;
            let mut targets = both.codes[n..].iter();
            let tcodes: Vec<u32> = target
                .iter()
                .map(|t| {
                    if t.is_empty() {
                        NONE
                    } else {
                        *targets.next().unwrap_or(&NONE)
                    }
                })
                .collect();
            one = Interned {
                codes: both.codes[..n].to_vec(),
                names: both.names,
            };
            second = tcodes;
            AxisCol {
                codes: &one.codes,
                second: (!second.is_empty()).then_some(second.as_slice()),
                names: &one.names,
            }
        }
    };
    let held: Vec<&str>;
    let held: &[&str] = match l.held_out {
        HeldOut::Values(v) => v,
        HeldOut::Fold(k) => {
            let mut names = ax.names.to_vec();
            if k >= names.len() {
                return Err(Error::Value(format!(
                    "fold {k} but only {} subjects are present (folds are 0..{})",
                    names.len(),
                    names.len().saturating_sub(1)
                )));
            }
            held = vec![*names.select_nth_unstable(k).1];
            &held
        }
    };
    if axis == Axis::Site {
        folded("held_out", held)?;
        folded("test_values", l.test_values)?;
        folded("train_values", l.train_values)?;
    }
    // Subject lists name identities, which are stripped and casefolded.
    let folded_lists = (axis == Axis::Subject)
        .then(|| [held, l.test_values, l.train_values].map(|list| keys(list)));
    let view = folded_lists
        .as_ref()
        .map(|k| k.each_ref().map(|c| views(c)));
    let [val, test, keep] = match &view {
        Some([v, t, k]) => [v.as_slice(), t.as_slice(), k.as_slice()],
        None => [held, l.test_values, l.train_values],
    };
    let lists = Lists { val, test, keep };
    let mut sides = assign(&ax, &lists, true)?;
    if let Dest::HeldToTest {
        val_fraction,
        group_by_identity,
    } = dest
    {
        // `assign` named the held-out records Val; here they are the test side.
        for s in sides.iter_mut() {
            *s = match *s {
                Side::Val => Side::Test,
                other => other,
            };
        }
        let rest: Vec<usize> = (0..sides.len())
            .filter(|&i| sides[i] == Side::Train)
            .collect();
        let groups: Option<Vec<u32>> = if group_by_identity {
            let id =
                ids.ok_or_else(|| Error::Value("a grouped remainder needs identities".into()))?;
            Some(rest.iter().map(|&i| id.ids.codes[i]).collect())
        } else {
            None
        };
        let p = partition(rest.len(), groups.as_deref(), val_fraction, 0.0, seed)?;
        for &j in &p.val {
            sides[rest[j]] = Side::Val;
        }
    }
    // The site owner lets a held-out site cover every site; the other owners refuse an empty train.
    let may_be_empty = axis == Axis::Site && dest == Dest::HeldToVal;
    if !may_be_empty && !sides.contains(&Side::Train) {
        return Err(Error::Value(
            "leave-one-out leaves the training split empty".into(),
        ));
    }
    Ok(sides)
}
