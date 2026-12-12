//! `Affine` / `RandomAffine` on the device as a data-checking stage: the Otsu border default
//! refuses borders the host refuses (non-finite, or constant so ITK's histogram is empty), which
//! the device reports in the item's status instead of syncing. Every other default writes 0.

use super::{Call, Plan};
use crate::core::error::Result;

/// The codes of `backend::cuda::transforms::otsu`.
pub const NON_FINITE: i32 = 1;
pub const EMPTY: i32 = 2;

pub const REASONS: super::Reasons = &[
    (
        NON_FINITE,
        NON_FINITE,
        "a non-finite border value under the Otsu default",
    ),
    (
        EMPTY,
        EMPTY,
        "constant borders under the Otsu default (empty histogram)",
    ),
];

pub fn describe(call: &Call) -> Result<Plan> {
    Ok(Plan {
        status: true,
        ..super::single(call)?
    })
}

/// The host's `pad_value::otsu_threshold` errors.
pub fn message(code: i32, _: &super::MsgCtx) -> String {
    match code {
        NON_FINITE => "Otsu threshold of non-finite values".into(),
        EMPTY => "Otsu threshold: the histogram of the borders is empty (constant borders)".into(),
        c => format!("Affine status {c}"),
    }
}
