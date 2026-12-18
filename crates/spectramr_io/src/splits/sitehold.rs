//! `SiteHold`: a site hold-out composed with a pre-split in the same call.
//!
//! `test` sites are the test side; `train` sites keep only their records in train (a train record
//! of another site is dropped). The pre-split names val and test records first; a site hold-out
//! that would move a pre-split val record to test raises, because the two disagree about it.

use super::super::core::error::{Error, Result};
use super::assign::{AxisCol, Lists, assign};
use super::identity::{Columns, SITE, intern};
use super::loo::{filled, folded};
use super::side::Side;

#[derive(Clone, Copy, Default)]
pub struct SiteHold<'a> {
    pub test: &'a [&'a str],
    pub train: &'a [&'a str],
}

impl SiteHold<'_> {
    pub fn is_empty(&self) -> bool {
        self.test.is_empty() && self.train.is_empty()
    }

    pub fn validate(&self) -> Result<()> {
        if !self.test.is_empty() && !self.train.is_empty() {
            return Err(Error::Value(
                "train_sites and test_sites are both declared; a test site cannot be trained on, \
                 so the pair is refused: name the test sites only"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Moves test-site records to the test side and drops train records outside `train`.
    pub(super) fn apply(&self, cols: &Columns<'_>, sides: &mut [Side]) -> Result<()> {
        if self.is_empty() {
            return Ok(());
        }
        let site = filled(cols.need(SITE, "a site hold-out")?, "site")?;
        folded("record site", &site)?;
        folded("test_sites", self.test)?;
        folded("train_sites", self.train)?;
        let one = intern(site.into_iter())?;
        let ax = AxisCol {
            codes: &one.codes,
            second: None,
            names: &one.names,
        };
        let lists = Lists {
            val: &[],
            test: self.test,
            keep: self.train,
        };
        for (i, (side, by_site)) in sides.iter_mut().zip(assign(&ax, &lists, true)?).enumerate() {
            match (by_site, *side) {
                (Side::Test, Side::Val) => {
                    return Err(Error::Value(format!(
                        "record {i} is a validation record of the pre-split but its site is a \
                         test site"
                    )));
                }
                (Side::Test, _) => *side = Side::Test,
                (Side::Dropped, Side::Train) => *side = Side::Dropped,
                _ => {}
            }
        }
        Ok(())
    }
}
