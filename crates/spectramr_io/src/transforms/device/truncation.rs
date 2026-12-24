//! `KSpaceTruncation` (`project::truncation`) on a device batch, whose images are its 5-D
//! images `(B, C, H, W, D)` (`is_image`). A k-space image (`kspace_dataset` and the name `input`, `target` or
//! `kspace`) is cut to its centred window; any other float or complex image is Fourier-resampled
//! through cuFFT in complex64 (complex128 for float64). A label map (item meta `<key>.type`)
//! raises the host's error; each image's `<key>.affine` scales its first two columns by
//! `H / kh` and `W / kw` on the device. `native_matrix` and a `voxel_spacing_mm` tensor follow
//! the host.
//!
//! params: `[kh, kw, h, w, n, then one mode per image: 0 cut, 1 complex64, 2 complex128]`; the
//! reads are the `n` images, their affines, then `voxel_spacing_mm`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::truncation::KSpaceTruncation;
use super::{Call, Output, Plan, batch, built_shared, has, image_kind, is_image};

const KSPACE_KEYS: [&str; 3] = ["input", "target", "kspace"];
pub const SPACING: &str = "voxel_spacing_mm";

/// The image keys of `call`, in batch order.
pub fn images<'a>(call: &'a Call) -> impl Iterator<Item = &'a str> + 'a {
    (call.inputs.iter())
        .filter(|(k, t)| t.shape.len() == 5 && k != SPACING && is_image(call, k))
        .map(|(k, _)| k.as_str())
}

pub fn describe(call: &Call) -> Result<Plan> {
    let b = batch(call)?;
    let ((kh, kw), cut) = built_shared(call, |s: &KSpaceTruncation| (s.size, s.kspace_dataset))?;
    let mut plan = Plan::default();
    let mut modes = Vec::new();
    let mut grid = None;
    for name in images(call).collect::<Vec<_>>() {
        let t = super::input(call, name)?;
        let (h, w) = (t.shape[2], t.shape[3]);
        if kh > h || kw > w {
            return Err(Error::Value(format!(
                "data.sampling.kspace_truncation [{kh}, {kw}] exceeds the in-plane size [{h}, \
                 {w}] of subject image '{name}'"
            )));
        }
        let mode = if cut && KSPACE_KEYS.contains(&name) {
            0.0
        } else if (0..b).any(|k| image_kind(call, k, name) == Some("label")) {
            return Err(Error::Value(format!(
                "image '{name}' is a label map in the image domain, which cannot be \
                 Fourier-resampled; drop it from the subject or the truncation"
            )));
        } else {
            match t.dtype {
                DType::F32 | DType::C64 => 1.0,
                DType::F64 | DType::C128 => 2.0,
                d => {
                    return Err(Error::Type(format!(
                        "KSpaceTruncation on the plane resamples float32, float64 or complex \
                         images, not {} ('{name}')",
                        d.name()
                    )));
                }
            }
        };
        grid = Some((h, w));
        modes.push(mode);
        plan.reads.push(name.into());
        let mut shape = t.shape.clone();
        (shape[2], shape[3]) = (kh, kw);
        plan.outputs.push(Output {
            key: name.into(),
            shape,
            dtype: t.dtype,
        });
    }
    let Some((h, w)) = grid else {
        return Ok(Plan::default());
    };
    let n = plan.reads.len();
    for j in 0..n {
        let key = format!("{}.affine", plan.reads[j]);
        if has(call, &key) {
            plan.reads.push(key.clone());
            plan.outputs.push(Output {
                key,
                shape: vec![b, 4, 4],
                dtype: DType::F64,
            });
        }
    }
    plan.outputs.push(Output {
        key: "native_matrix".into(),
        shape: vec![b, 2],
        dtype: DType::I64,
    });
    if let Some((_, s)) = call.inputs.iter().find(|(k, _)| k == SPACING) {
        if s.shape.len() > 2 {
            return Err(Error::Unsupported(format!(
                "KSpaceTruncation on the plane scales a 0-d or 1-d voxel_spacing_mm, not {:?}",
                &s.shape[1..]
            )));
        }
        let n = s.shape.get(1).copied().unwrap_or(1);
        if n != 1 && n != 2 {
            return Err(Error::Runtime(format!(
                "The size of tensor a ({n}) must match the size of tensor b (2) at \
                 non-singleton dimension 0"
            )));
        }
        if ![DType::F32, DType::F64, DType::I64, DType::I32].contains(&s.dtype) {
            return Err(Error::Type(format!(
                "voxel_spacing_mm of dtype {} is not scaled on the plane",
                s.dtype.name()
            )));
        }
        plan.reads.push(SPACING.into());
        plan.outputs.push(Output {
            key: SPACING.into(),
            shape: vec![b, 2],
            dtype: DType::F32,
        });
    }
    plan.params = [kh as f64, kw as f64, h as f64, w as f64, n as f64]
        .into_iter()
        .chain(modes)
        .collect();
    Ok(plan)
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: KSpaceTruncation status {code}")
}
