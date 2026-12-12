//! `ForegroundMaskExtractor` (`project::foreground`): a label map `(B, 1, X, Y, Z)` of the
//! source's dtype at `mask_name`, from each item's first channel; nothing when the batch already
//! holds `mask_name`, the host's error when it lacks the source.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::foreground::ForegroundMask;
use super::{Call, Output, Plan, built_shared, has, image5, like};

/// The source dtypes the device lifts as the host's `intensity` does.
pub const DTYPES: [DType; 9] = [
    DType::F32,
    DType::F64,
    DType::C64,
    DType::C128,
    DType::U8,
    DType::U16,
    DType::I16,
    DType::I32,
    DType::F16,
];

pub fn describe(call: &Call) -> Result<Plan> {
    let (source, mask, threshold) = built_shared(call, |s: &ForegroundMask| {
        (s.source.clone(), s.mask_name.clone(), s.threshold.to_bits())
    })?;
    if !has(call, &source) {
        return Err(Error::Key(format!(
            "ForegroundMaskExtractor: source image '{source}' is missing from the subject; there \
             is nothing to derive a mask from."
        )));
    }
    if has(call, &mask) {
        return Ok(Plan::default());
    }
    let t = super::input(call, &source)?;
    image5(call.name, &source, t)?;
    if !DTYPES.contains(&t.dtype) {
        return Err(Error::Type(format!(
            "ForegroundMaskExtractor of torch.{}",
            t.dtype.name()
        )));
    }
    let mut shape = t.shape.clone();
    shape[1] = 1;
    Ok(Plan {
        reads: vec![source.clone()],
        outputs: vec![Output {
            key: mask.clone(),
            shape,
            dtype: mask_dtype(t.dtype),
        }],
        params: vec![f64::from(f64::from_bits(threshold) as f32)],
        like: vec![like(&mask, &source, "label")],
        ..Plan::default()
    })
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: ForegroundMaskExtractor status {code}")
}

/// The mask's dtype: the source's, except uint16, which the host lift returns as int32 (the
/// plane's images hold no uint16).
fn mask_dtype(source: DType) -> DType {
    match source {
        DType::U16 => DType::I32,
        d => d,
    }
}
