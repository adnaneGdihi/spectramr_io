//! The side of a split a record lands on, and the one table of the names a manifest gives them.

use super::super::core::names::{List, Names};

/// `Dropped` records join no side (outside `train_values`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Side {
    Train,
    Val,
    Test,
    Dropped,
}

pub(super) const NAMES: Names<Side> = Names::parallel(
    &["train", "val", "test"],
    &[Side::Train, Side::Val, Side::Test],
    "unknown side {name:?}; expected one of {legal}",
    List::Brackets,
);

impl Side {
    pub(super) fn label(self) -> &'static str {
        ["train", "val", "test", "dropped"][self as usize]
    }
}
