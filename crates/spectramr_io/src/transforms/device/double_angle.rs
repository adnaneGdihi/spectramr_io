//! `DoubleAngleB1` (`project::double_angle_b1`) on a batch: per item the map
//! `acos(clamp(S_1 / (2 S_0 + 1e-8), -1, 1)) / alpha` from channel 0 and channel `stride` of the
//! recon, as a new `(B, 1, H, W, D)` image `output` in the recon's dtype. The stamped
//! `[count, stride]` layout is host meta, read and checked here with the host's own functions,
//! and dropped from the batch as the host stage consumes it.
//!
//! Tables: each item's `stride` as `u32`. Params: `[alpha in radians, 1e-8]`, both rounded to the
//! recon's precision on the device as the host's `T::from_f64`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::double_angle_b1::{
    DoubleAngleB1, check_count, check_layout, layout_meta, stamped_without_angle,
};
use super::{Call, Output, Plan, batch, built_shared, has, input, like, meta};

pub fn describe(call: &Call) -> Result<Plan> {
    let (key, output, layout, deg) = built_shared(call, |s: &DoubleAngleB1| {
        (
            s.key.clone(),
            s.output.clone(),
            s.layout.clone(),
            s.flip_deg.map(f64::to_bits),
        )
    })?;
    let b = batch(call)?;
    if has(call, &layout) {
        return Err(Error::Unsupported(format!(
            "DoubleAngleB1 reads {layout:?} as host meta, not as a tensor"
        )));
    }
    let Some(deg) = deg.map(f64::from_bits) else {
        if (0..b).any(|k| meta(call, k, &layout).is_some()) {
            return Err(stamped_without_angle(&layout));
        }
        return Ok(Plan::default());
    };
    let mut tables = Vec::with_capacity(4 * b);
    let mut x = None;
    for k in 0..b {
        let (count, stride) = layout_meta(&layout, meta(call, k, &layout))?;
        check_count(count)?;
        let t = input(call, &key)?;
        check_layout(&key, (count, stride), &t.shape[1..])?;
        let s = u32::try_from(stride)
            .map_err(|_| Error::Unsupported(format!("DoubleAngleB1: stride {stride}")))?;
        tables.extend_from_slice(&s.to_le_bytes());
        x = Some(t);
    }
    let Some(x) = x else {
        return Ok(Plan::default());
    };
    if !matches!(x.dtype, DType::F32 | DType::F64) {
        return Err(Error::Unsupported(format!(
            "DoubleAngleB1 of a {} recon",
            x.dtype.name()
        )));
    }
    let mut shape = x.shape.clone();
    shape[1] = 1;
    Ok(Plan {
        reads: vec![key.clone()],
        outputs: vec![Output {
            key: output.clone(),
            shape,
            dtype: x.dtype,
        }],
        tables,
        params: vec![deg.to_radians(), 1e-8],
        drops: vec![layout],
        like: vec![like(&output, &key, "intensity")],
        ..Plan::default()
    })
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: DoubleAngleB1 status {code}")
}
