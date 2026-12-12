//! `RescaleIntensity` on the device as a Subject stage, so a masked item can read the batch's
//! `<image>.mask` (`masked.rs`). Where the host leaves an item unchanged and warns (an empty mask,
//! a constant item), the device leaves it unchanged too and writes a warning code, which the
//! status fold turns into the host's `RuntimeWarning` without stopping the batch.

use super::{Call, Plan};
use crate::core::error::Result;
use crate::transforms::stage::filters::{RESCALE_CONSTANT, RESCALE_EMPTY_MASK};

/// The host's `Rescaled::EmptyMask` and `Rescaled::Constant` (`transforms/rescale.rs`).
pub const REASONS: super::Reasons = &[(-2, -2, RESCALE_CONSTANT), (-1, -1, RESCALE_EMPTY_MASK)];

pub fn describe(call: &Call) -> Result<Plan> {
    let mut p = super::masked::read(call, super::single(call)?)?;
    p.status = true;
    Ok(p)
}

/// `stage::filters::RescaleIntensity`'s warning text for the image `m.image`.
pub fn message(code: i32, m: &super::MsgCtx) -> String {
    match REASONS.iter().find(|r| r.0 == code) {
        Some(r) => format!(
            "Rescaling image \"{}\" not possible because {}",
            m.image, r.2
        ),
        None => format!("{}: RescaleIntensity status {code}", m.file_id),
    }
}
