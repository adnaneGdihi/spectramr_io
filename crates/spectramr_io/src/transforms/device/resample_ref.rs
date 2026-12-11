//! `_ResampleToReferenceTransform` (`project::resample_ref`): `name` centre-cropped and
//! zero-padded to `reference`'s spatial shape (when `crop_pad`) through the crop/pad gather, its
//! type set to intensity and its affine replaced by the reference's (a device copy).
//!
//! Tables and params are `crop_pad`'s for the one key; the reads are `name`, then
//! `"<reference>.affine"` when the batch carries affines.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::pad::{PadMode, pad_map};
use super::super::project::resample_ref::{ResampleToReference, plan};
use super::{Call, Output, Plan, built_shared, has, image5, input, like};

pub fn describe(call: &Call) -> Result<Plan> {
    let (name, reference, crop_pad) = built_shared(call, |s: &ResampleToReference| {
        (s.name.clone(), s.reference.clone(), s.crop_pad)
    })?;
    let r = image5(call.name, &reference, input(call, &reference)?)?;
    let x = input(call, &name)?;
    let d = image5(call.name, &name, x)?;
    let src = [d[2], d[3], d[4]];
    let tgt = if crop_pad { [r[2], r[3], r[4]] } else { src };
    let (crop, pad) = plan(src, tgt);
    let mut maps = Vec::new();
    for a in 0..3 {
        let m = pad_map(src[a], pad[2 * a], pad[2 * a + 1], PadMode::Constant, a)?;
        maps.extend(
            m[crop[2 * a]..m.len() - crop[2 * a + 1]]
                .iter()
                .map(|&v| v.max(-1) as i32),
        );
    }
    let mut tables: Vec<u8> = (0..d[0])
        .flat_map(|_| maps.iter().flat_map(|v| v.to_ne_bytes()))
        .collect();
    tables.resize(tables.len().div_ceil(16) * 16 + 16 * d[0], 0);
    if !matches!(x.dtype.size(), 1 | 2 | 4 | 8 | 16) {
        return Err(Error::Unsupported(format!(
            "{}: {name} of {:?} has no device gather",
            call.name, x.dtype
        )));
    }
    let mut shape = x.shape.clone();
    shape[2..].copy_from_slice(&tgt[..x.shape.len() - 2]);
    let mut plan = Plan {
        reads: vec![name.clone()],
        outputs: vec![Output {
            key: name.clone(),
            shape,
            dtype: x.dtype,
        }],
        tables,
        params: vec![tgt[0] as f64, tgt[1] as f64, tgt[2] as f64, 0.0],
        like: vec![like(&name, &name, "intensity")],
        ..Plan::default()
    };
    let (own, other) = (format!("{name}.affine"), format!("{reference}.affine"));
    if has(call, &own) || has(call, &other) {
        if !has(call, &other) {
            return Err(Error::Unsupported(format!(
                "{}: {name} carries an affine and the reference {reference} none; the device \
                 batch needs the reference's affine to write",
                call.name
            )));
        }
        plan.reads.push(other);
        plan.outputs.push(Output {
            key: own,
            shape: vec![d[0], 4, 4],
            dtype: DType::F64,
        });
    }
    Ok(plan)
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: _ResampleToReferenceTransform status {code}")
}
