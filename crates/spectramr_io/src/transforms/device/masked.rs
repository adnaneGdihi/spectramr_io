//! Device masked modes (`ZNormalization` / `RescaleIntensity` with a `masking_method`): the host
//! computes each mask from the method in Python; the device reads it from the batch entry
//! `<image>.mask` (bool or uint8, the image's shape, the batch's device). An item with
//! `masked: true` and no such entry raises, naming the key; it never runs unmasked.

use super::{Call, Plan, input};
use crate::core::dtype::DType;
use crate::core::error::{Error, Result};
use crate::core::meta::Meta;

/// The batch key a masked stage on `image` reads.
pub fn key(image: &str) -> String {
    format!("{image}.mask")
}

/// Each item's `masked` option (absent: false).
pub fn flags(name: &str, items: &[Vec<(String, Meta)>]) -> Result<Vec<bool>> {
    items
        .iter()
        .map(
            |o| match o.iter().find(|(k, _)| k == "masked").map(|(_, v)| v) {
                None => Ok(false),
                Some(Meta::Bool(b)) => Ok(*b),
                Some(v) => Err(Error::Type(format!(
                    "{name}: option masked must be a bool, got {v:?}"
                ))),
            },
        )
        .collect()
}

/// `plan` with `<image>.mask` appended to its reads when an item is masked, after checking the
/// entry against the image.
pub fn read(call: &Call, mut plan: Plan) -> Result<Plan> {
    if !flags(call.name, call.items)?.contains(&true) {
        return Ok(plan);
    }
    let k = key(call.image);
    let m = input(call, &k).map_err(|_| {
        Error::Key(format!(
            "{}: masked: true reads the batch entry {k:?}, which the batch does not hold",
            call.name
        ))
    })?;
    if !matches!(m.dtype, DType::Bool | DType::U8) {
        return Err(Error::Type(format!(
            "{}: {k:?} must be bool or uint8, got {}",
            call.name,
            m.dtype.name()
        )));
    }
    let x = input(call, call.image)?;
    if m.shape != x.shape {
        return Err(Error::Value(format!(
            "{}: {k:?} has shape {:?}, the image {:?} {:?}",
            call.name, m.shape, call.image, x.shape
        )));
    }
    plan.reads.push(k);
    Ok(plan)
}

/// One item's options with `masked` cleared, for the stage's spec (the mask is the batch's).
pub fn unmasked(o: &[(String, Meta)]) -> Vec<(String, Meta)> {
    o.iter()
        .map(|(k, v)| match k.as_str() {
            "masked" => (k.clone(), Meta::Bool(false)),
            _ => (k.clone(), v.clone()),
        })
        .collect()
}
