//! The batch-exit precision step, `data/collation/precision_guard.py::check_batch_precision`:
//! each image or k-space payload of a collated batch must carry the dtype the plan serves its
//! kind in (`PrecisionPlan::check`, the one check). It only reads dtypes: narrowing and the
//! float16 pairs under `half` happen per item at the chain exit (`chain_precision.narrow`),
//! before collation, so the collate stacks the pairs as they come. `header` mode is not checked.
//! Equivalence: the owner's pass or raise and message. Peak memory: none.

use super::super::core::dtype::DType;
use super::super::core::error::Result;
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::super::sample::pyrepr;

/// The payload keys the guard checks, in its order.
pub const CHECKED_KEYS: [&str; 5] = ["input", "target", "kspace", "image", "masked_kspace"];

/// Check `entries` (key, dtype of the tensor found under it); keys outside [`CHECKED_KEYS`]
/// and integer or boolean tensors are skipped, as the owner skips them.
pub fn check_batch(plan: &PrecisionPlan, entries: &[(&str, DType)]) -> Result<()> {
    if plan.mode == Mode::Header {
        return Ok(());
    }
    for key in CHECKED_KEYS {
        let Some(&(_, dt)) = entries.iter().find(|(k, _)| *k == key) else {
            continue;
        };
        let floating = matches!(dt, DType::F16 | DType::BF16 | DType::F32 | DType::F64);
        if floating || dt.is_complex() {
            plan.check(dt, dt, &format!("batch[{}]", pyrepr::string(key)))?;
        }
    }
    Ok(())
}
