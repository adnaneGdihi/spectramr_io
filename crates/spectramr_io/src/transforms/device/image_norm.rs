//! `ImageNormalizationTransform` on the device: a z-score under `zero_std: "refuse"` reports a
//! constant item in its status, where the host raises; every other option set checks no data.

use super::{Call, Plan};
use crate::core::error::Result;
use crate::transforms::project::normalize::{ImageNormalization, constant_image};

/// A constant item (std 0): the host's RuntimeError.
pub const CONSTANT: i32 = 1;

pub const REASONS: super::Reasons = &[(CONSTANT, CONSTANT, "the item's standard deviation is 0")];

pub fn describe(call: &Call) -> Result<Plan> {
    let mut plan = super::single(call)?;
    for item in call.items {
        plan.status |= super::build::<ImageNormalization>(item.clone())?.refuses_constant();
    }
    Ok(plan)
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    match code {
        CONSTANT => format!("{}: {}", m.file_id, constant_image(m.image)),
        c => format!("{}: ImageNormalizationTransform status {c}", m.file_id),
    }
}
