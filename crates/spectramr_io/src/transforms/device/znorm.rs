//! `ZNormalization` on the device as a data-checking stage: the host raises on an item whose
//! standard deviation is 0, which the device cannot do without a sync, so the stage reads and
//! writes `image` like any single-output transform and reports a constant item in its status.

use super::{Call, Plan};
use crate::core::error::Result;

/// A constant item (std 0): the host's RuntimeError.
pub const CONSTANT: i32 = 1;

pub const REASONS: super::Reasons = &[(CONSTANT, CONSTANT, "the item's standard deviation is 0")];

pub fn describe(call: &Call) -> Result<Plan> {
    super::masked::read(
        call,
        Plan {
            status: true,
            ..super::single(call)?
        },
    )
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    match code {
        CONSTANT => format!(
            "{file_id}: Standard deviation is 0 for masked values in image \"input\" (None)"
        ),
        c => format!("{file_id}: ZNormalization status {c}"),
    }
}
