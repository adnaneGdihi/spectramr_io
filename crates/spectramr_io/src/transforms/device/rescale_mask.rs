//! `RescaleIntensity` on the device as a Subject stage so a masked item can read the batch's
//! `<image>.mask` (`masked.rs`); it checks no data, so it writes no status.

use super::{Call, Plan};
use crate::core::error::Result;

pub const REASONS: super::Reasons = &[];

pub fn describe(call: &Call) -> Result<Plan> {
    super::masked::read(call, super::single(call)?)
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    format!("{}: RescaleIntensity status {code}", m.file_id)
}
