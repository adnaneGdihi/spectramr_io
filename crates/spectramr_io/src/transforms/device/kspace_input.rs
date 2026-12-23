//! `_KSpaceToInputTransform` (`project::bookkeeping::KSpaceToInput`): `input`, and `target` when
//! the batch has none, become copies of the k-space of the host's `acquired_source`. A batch with
//! none is left as it is, and its own measurement never becomes the `target`.

use super::super::super::core::error::Result;
use super::super::project::acquired_source::acquired_source;
use super::super::project::bookkeeping::KSPACE_TO_INPUT;
use super::{Call, Output, Plan, has, input};

pub fn describe(call: &Call) -> Result<Plan> {
    let Some(source) = acquired_source(KSPACE_TO_INPUT, |k| has(call, k))? else {
        return Ok(Plan::default());
    };
    let (key, t) = (source.key, input(call, source.key)?);
    let mut plan = Plan {
        reads: vec![key.into()],
        ..Plan::default()
    };
    let keys: &[&str] = if has(call, "target") || source.own() {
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
