//! Two stages whose device form is a check or a per-voxel filter described from shapes alone:
//!
//! - `RefuseSpatialAugmentationOfPaddedSlice`: each item's `acquired_extent` `int64 (B, 6)`
//!   against the spatial grid of the batch image (`call.image`, the host's first image); status
//!   1 where the offset is not zero or the size not the grid. The host's text names the item's
//!   acquisition; the device's names the grid only (the stamp stays on the device).
//! - `PhaseResidualTransform` (`project::phase_residual`): one `(B, C', X, Y, Z)` residual per
//!   present key, `C'` the complex channel count. Params: per key `[real_pairs, k]`
//!   (`real_pairs`: 0 complex, 1 even real halves, 2 odd real).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::bookkeeping::ACQUIRED_EXTENT_KEY;
use super::super::project::intensity_aug::torch_int_name;
use super::super::project::phase_residual::PhaseResidual;
use super::heads::shared_options;
use super::{Call, Output, Plan, build, has, input};

pub const OFF_GRID: i32 = 1;
pub const REASONS: super::Reasons = &[(
    OFF_GRID,
    OFF_GRID,
    "a spatial augmentation moved the acquired region",
)];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    match code {
        OFF_GRID => format!(
            "{file_id}: a spatial augmentation ran on a zero-padded slice ({file_id}: its acquisition is not \
             the grid); the twin runs on the acquired region only, which the augmentation has \
             moved. Disable spatial augmentation for this arm, or serve slices at least \
             data.sampling.patch_size."
        ),
        c => format!("{file_id}: RefuseSpatialAugmentationOfPaddedSlice status {c}"),
    }
}

pub fn refuse_padded(call: &Call) -> Result<Plan> {
    if !has(call, ACQUIRED_EXTENT_KEY) {
        return Err(Error::Value(format!(
            "subject carries no '{ACQUIRED_EXTENT_KEY}' stamp to check"
        )));
    }
    let t = input(call, ACQUIRED_EXTENT_KEY)?;
    if t.dtype != DType::I64 || t.shape.len() != 2 || t.shape[1] != 6 {
        return Err(Error::Unsupported(format!(
            "{}: {ACQUIRED_EXTENT_KEY} on the device is int64 (B, 6), got {} {:?}",
            call.name,
            t.dtype.name(),
            t.shape
        )));
    }
    let x = input(call, call.image)?;
    if x.shape.len() != 5 {
        return Err(Error::Unsupported(format!(
            "{}: the grid image {:?} must be (B, C, X, Y, Z), got {:?}",
            call.name, call.image, x.shape
        )));
    }
    Ok(Plan {
        reads: vec![ACQUIRED_EXTENT_KEY.into()],
        status: true,
        params: x.shape[2..].iter().map(|&v| v as f64).collect(),
        ..Plan::default()
    })
}

pub fn phase_residual(call: &Call) -> Result<Plan> {
    let st: PhaseResidual = build(shared_options(call)?.clone())?;
    let mut p = Plan::default();
    for key in st.keys.iter().filter(|k| has(call, k)) {
        let t = input(call, key)?;
        if t.shape.len() < 4 {
            continue;
        }
        if t.shape.len() != 5 {
            return Err(Error::Value(format!(
                "PhaseResidualTransform on the plane reads (C, X, Y, Z) images; {key:?} has \
                 shape {:?}",
                &t.shape[1..]
            )));
        }
        let c = t.shape[1];
        let (pairs, cc, real) = match t.dtype {
            DType::C64 => (0, c, DType::F32),
            DType::C128 => (0, c, DType::F64),
            d @ (DType::F32 | DType::F64) if c % 2 == 0 => (1, c / 2, d),
            d @ (DType::F32 | DType::F64) => (2, c, d),
            d => {
                return Err(match torch_int_name(d) {
                    Some(n) => Error::Runtime(format!(
                        "Expected both inputs to be Half, Float or Double tensors but got {n} \
                         and {n}"
                    )),
                    None => Error::Type(format!(
                        "PhaseResidualTransform on the plane reads float32, float64, complex64, \
                         complex128 or integer images, not torch.{}",
                        d.name()
                    )),
                });
            }
        };
        let name = if st.keys.len() == 1 {
            st.output_key.clone()
        } else {
            format!("{}_{key}", st.output_key)
        };
        let mut shape = t.shape.clone();
        shape[1] = cc;
        p.reads.push(key.clone());
        p.like.push(super::like(&name, key, ""));
        p.outputs.push(Output {
            key: name,
            shape,
            dtype: real,
        });
        p.params.extend([f64::from(pairs), st.kernel_size as f64]);
    }
    Ok(p)
}
