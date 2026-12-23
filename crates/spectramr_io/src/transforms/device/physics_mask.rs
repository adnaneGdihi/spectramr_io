//! `PhysicsInformedMasking` (`project::physics_mask`) on a batch: the k-space of the host's
//! `acquired_source` (none: a no-op) times the stage's per-shape mask, broadcast over coils and
//! `D`. The mask is the host's own (`LoaderMask::get`, cached per shape on the shared core handle)
//! and uploaded as a table; owner-replayed masks are a host-only path. Writes, in the host's order:
//! `realised_acceleration` `(B,)` float32, `input` and `measured_kspace` (the masked k-space, NaN
//! canonical), the host-side `mask_source_key`, `target` (the unmasked k-space when absent; a
//! complex `target` re-interleaved `(B, 2C, ...)`) and `mask`, float32 `(B, 1, n1, n2, D)`.
//!
//! Tables: the `(n1, n2)` mask packed eight bins to a byte (`Built::bits`). Params:
//! `[realised, target mode, windowed, rows, band start, band end]`, the mode 0 (a real `target`,
//! untouched), 1 (a copy of the k-space) or 2 (a complex `target` re-interleaved).
//!
//! `windowed` is the `equispaced` pattern: the table holds the lattice of the whole axis and the
//! kernels cut it to each item's acquired lines, so `realised` is per item and the status is the
//! host's [`LineFault`]. The other patterns report no status.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::masks::lattice::LineFault;
use super::super::super::masks::loader;
use super::super::project::acquired_source::{SOURCE_KEY, acquired_source};
use super::super::project::physics_mask::{
    NAME, PhysicsMasking, line_fault, not_real, odd_channels,
};
use super::{Call, Output, Plan, batch, build_with, has, input, like, mask_like};
use std::sync::Arc;

pub const KEEP: u8 = 0;
pub const COPY: u8 = 1;
pub const INTERLEAVE: u8 = 2;

pub fn describe(call: &Call) -> Result<Plan> {
    let Some(source) = acquired_source(NAME, |k| has(call, k))? else {
        return Ok(Plan::default());
    };
    let (key, makes_target) = (source.key, source.makes_target(NAME)?);
    let b = batch(call)?;
    let x = input(call, key)?;
    if x.shape.len() != 5 {
        return Err(Error::Unsupported(format!(
            "PhysicsInformedMasking reads a (B, 2C, n1, n2, D) k-space, not {:?}",
            x.shape
        )));
    }
    let sh = &x.shape[1..];
    if !sh[0].is_multiple_of(2) {
        return Err(odd_channels(sh[0]));
    }
    let mut shared = None;
    for (k, o) in call.items.iter().enumerate() {
        let st: PhysicsMasking =
            build_with(o.clone(), call.res.get(k).map_or(&[][..], |r| r.as_slice()))?;
        match &shared {
            Some(m) if !Arc::ptr_eq(m, &st.mask) => {
                return Err(Error::Unsupported(
                    "PhysicsInformedMasking: the items of one device call must share one mask"
                        .into(),
                ));
            }
            Some(_) => {}
            None => shared = Some(st.mask),
        }
    }
    let mask = shared.ok_or_else(|| Error::Value("PhysicsInformedMasking: no items".into()))?;
    let built = mask.get(sh[1], sh[2])?;
    let windowed = mask.pattern.follows_acquired_lines();
    let band = loader::band(if mask.rows { sh[1] } else { sh[2] }, mask.center_fraction);
    if !matches!(x.dtype, DType::F32 | DType::F64) {
        return Err(not_real(sh, x.dtype));
    }
    let mut outputs = vec![
        Output {
            key: "realised_acceleration".into(),
            shape: vec![b],
            dtype: DType::F32,
        },
        Output {
            key: "input".into(),
            shape: x.shape.clone(),
            dtype: x.dtype,
        },
        Output {
            key: "measured_kspace".into(),
            shape: x.shape.clone(),
            dtype: x.dtype,
        },
    ];
    let mut like_rows = vec![
        like("input", key, "intensity"),
        like("measured_kspace", key, "intensity"),
    ];
    let mut reads = vec![key.to_owned()];
    let mode = match (!makes_target).then(|| input(call, "target")).transpose()? {
        None => {
            outputs.push(Output {
                key: "target".into(),
                shape: x.shape.clone(),
                dtype: x.dtype,
            });
            like_rows.push(like("target", key, "intensity"));
            COPY
        }
        Some(t) if t.dtype.is_complex() && t.shape.len() >= 2 => {
            let mut shape = t.shape.clone();
            shape[1] *= 2;
            let dtype = if t.dtype == DType::C64 {
                DType::F32
            } else {
                DType::F64
            };
            outputs.push(Output {
                key: "target".into(),
                shape,
                dtype,
            });
            like_rows.push(like("target", "target", ""));
            reads.push("target".into());
            INTERLEAVE
        }
        Some(_) => KEEP,
    };
    outputs.push(mask_like("mask", x));
    like_rows.push(like("mask", key, "label"));
    let stamp = (source.own()).then(|| (SOURCE_KEY.into(), vec![Meta::Str(key.into()); b]));
    Ok(Plan {
        host: stamp.into_iter().collect(),
        reads,
        outputs,
        tables: built.bits.clone(),
        status: windowed,
        params: vec![
            built.realised,
            f64::from(mode),
            f64::from(u8::from(windowed)),
            f64::from(u8::from(mask.rows)),
            band.start as f64,
            band.end as f64,
        ],
        like: like_rows,
        ..Plan::default()
    })
}

const fn reason(k: usize) -> (i32, i32, &'static str) {
    let (f, text) = LineFault::ALL[k];
    (f as i32, f as i32, text)
}

pub const REASONS: super::Reasons = &[reason(0), reason(1), reason(2), reason(3)];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    match LineFault::ALL.iter().find(|(f, _)| *f as i32 == code) {
        Some((f, _)) => line_fault(file_id, *f),
        None => format!("{file_id}: PhysicsInformedMasking status {code}"),
    }
}
