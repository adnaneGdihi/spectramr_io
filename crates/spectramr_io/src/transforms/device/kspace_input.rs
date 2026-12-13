//! `_KSpaceToInputTransform` (`project::bookkeeping::KSpaceToInput`): `input`, and `target` when
//! the batch has none, become copies of `kspace_raw` (else `kspace`). A batch with neither is
//! left as it is.

use super::super::super::core::error::Result;
use super::{Call, Output, Plan};

pub fn describe(call: &Call) -> Result<Plan> {
    let has = |k: &str| call.inputs.iter().any(|(n, _)| n == k);
    let Some((key, t)) = ["kspace_raw", "kspace"]
        .iter()
        .find_map(|k| call.inputs.iter().find(|(n, _)| n == k))
    else {
        return Ok(Plan::default());
    };
    let mut plan = Plan {
        reads: vec![key.clone()],
        ..Plan::default()
    };
    let keys: &[&str] = if has("target") {
        &["input"]
    } else {
        &["input", "target"]
    };
    for k in keys {
        plan.like.push(super::like(k, key, "intensity"));
        plan.outputs.push(Output {
            key: (*k).into(),
            shape: t.shape.clone(),
            dtype: t.dtype,
        });
    }
    Ok(plan)
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: _KSpaceToInputTransform status {code}")
}
