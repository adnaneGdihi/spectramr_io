//! `FixedScale` on the device: each named uint8 key present in the batch becomes `x / divisor`
//! in the precision plan's float dtype, a dtype-changing stage. The host's float32 path divides
//! in float32 and rounds to float16 from there; float64 divides in float64.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::stage::source_scale::FixedScale;
use super::{Call, Output, Plan, build};

pub fn describe(call: &Call) -> Result<Plan> {
    let mut all = call.items.iter().map(|o| build::<FixedScale>(o.clone()));
    let f = all
        .next()
        .ok_or_else(|| Error::Value("FixedScale: no items".into()))??;
    for g in all {
        let g = g?;
        if (&g.keys, g.divisor, &g.plan) != (&f.keys, f.divisor, &f.plan) {
            return Err(Error::Unsupported(
                "FixedScale: the items of one device call must share the stage's options".into(),
            ));
        }
    }
    let to = f.plan.as_float(DType::U8)?;
    let code = match to {
        DType::F32 => 0.0,
        DType::F64 => 1.0,
        DType::F16 => 2.0,
        d => {
            return Err(Error::Type(format!(
                "the dataset holds no float32 array as {}",
                d.name()
            )));
        }
    };
    let mut plan = Plan {
        params: vec![f.divisor, code],
        ..Plan::default()
    };
    for key in &f.keys {
        let Some((_, t)) = call.inputs.iter().find(|(k, _)| k == key) else {
            continue;
        };
        if t.dtype != DType::U8 {
            return Err(Error::Type(format!(
                "FixedScale scales uint8 images; {key:?} holds {}",
                t.dtype.name()
            )));
        }
        plan.reads.push(key.clone());
        plan.outputs.push(Output {
            key: key.clone(),
            shape: t.shape.clone(),
            dtype: to,
        });
    }
    Ok(plan)
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: FixedScale status {code}")
}
