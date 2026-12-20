//! `PreSplit`: the data ships the validation and test records; nothing is computed.
//!
//! Records are named by a `split_hint` column, by subject, by file id or by index; train is the
//! rest. Subjects and ids go through `assign`, so an unlisted value or a value in both lists
//! raises there; a record listed twice by index raises here. The disjointness of the sides is the
//! postcondition `split` checks for every strategy.

use super::super::core::error::{Error, Result};
use super::assign::{AxisCol, Lists, assign};
use super::casefold::{keys, views};
use super::identity::{Columns, Identities, SPLIT_HINT, intern};
use super::side::{self, Side};

pub enum PreSplit<'a> {
    Hints,
    Ids {
        val: &'a [&'a str],
        test: &'a [&'a str],
    },
    Subjects {
        val: &'a [&'a str],
        test: &'a [&'a str],
    },
    /// `allow_overlap` skips the subject and file disjointness check and reports the counts.
    Indices {
        val: &'a [usize],
        test: &'a [usize],
        allow_overlap: bool,
    },
}

impl PreSplit<'_> {
    /// Subjects and indices read identities; ids read the file field of the identity columns.
    pub fn needs_identity(&self) -> bool {
        matches!(self, PreSplit::Subjects { .. }) || self.allows_overlap()
    }

    pub fn allows_overlap(&self) -> bool {
        matches!(
            self,
            PreSplit::Indices {
                allow_overlap: true,
                ..
            }
        )
    }
}

fn hints(cols: &Columns<'_>) -> Result<Vec<Side>> {
    let col = cols.need(SPLIT_HINT, "a pre-split by hints")?;
    col.iter()
        .enumerate()
        .map(|(i, h)| {
            let h = h.ok_or_else(|| Error::Value(format!("record {i} has no split_hint")))?;
            side::NAMES
                .parse_after(&format!("record {i} split_hint"), h)
                .map_err(Into::into)
        })
        .collect()
}

fn indices(n: usize, val: &[usize], test: &[usize]) -> Result<Vec<Side>> {
    let mut sides = vec![Side::Train; n];
    for (list, to) in [(val, Side::Val), (test, Side::Test)] {
        for &i in list {
            if i >= n {
                return Err(Error::Value(format!(
                    "pre_split index {i} is out of range for {n} records"
                )));
            }
            if sides[i] != Side::Train {
                return Err(Error::Value(format!(
                    "pre_split index {i} is listed more than once or in both the val and test lists"
                )));
            }
            sides[i] = to;
        }
    }
    Ok(sides)
}

pub(super) fn run(
    cols: &Columns<'_>,
    ids: Option<&Identities<'_>>,
    p: &PreSplit<'_>,
) -> Result<Vec<Side>> {
    let n = cols.rows_required()?;
    match p {
        PreSplit::Hints => hints(cols),
        PreSplit::Indices { val, test, .. } => indices(n, val, test),
        PreSplit::Ids { val, test } => {
            let files: Result<Vec<&str>> = (0..n)
                .map(|i| {
                    cols.row(i)
                        .file()
                        .ok_or_else(|| Error::Value(format!("record {i} has no file field")))
                })
                .collect();
            let files = intern(files?.into_iter())?;
            let ax = AxisCol {
                codes: &files.codes,
                second: None,
                names: &files.names,
            };
            assign(
                &ax,
                &Lists {
                    val,
                    test,
                    keep: &[],
                },
                true,
            )
        }
        PreSplit::Subjects { val, test } => {
            let ids = ids.ok_or_else(|| Error::Value("subject lists need identities".into()))?;
            if let Some(i) = ids.first_file_only {
                return Err(Error::Value(format!(
                    "record {i} carries no subject id: a subject split cannot keep its repeat \
                     scans together; name the sub-* directory or give a subject field"
                )));
            }
            let ax = AxisCol {
                codes: &ids.ids.codes,
                second: None,
                names: &ids.ids.names,
            };
            let (val, test) = (keys(val), keys(test));
            let (val, test) = (views(&val), views(&test));
            assign(
                &ax,
                &Lists {
                    val: &val,
                    test: &test,
                    keep: &[],
                },
                true,
            )
        }
    }
}
