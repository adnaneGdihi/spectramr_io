//! `Sim2RankDegradationTransform` on the device: `input` `(B, C, W, H, D)` permuted to each item's
//! canonical `(D, C, PE, RO)`, one device degradation call per item at that item's `(θ, master)`
//! (`backend::cuda::degrade`, the same op bodies the device degrade stage runs), and permuted
//! back. The draws are the host stage's (`project::sim2rank::fresh`) from each item's `file_id`
//! and `slice_index`, so they are bitwise the host's; they are planned here from host values and
//! never read from the device.
//!
//! Geometry: `voxel_mm` comes from the item's `spacing` `(W, H, D)` mm in `meta`, else from the
//! input image's host affine (`sample::geometry::spacing`, the host's own read). An op that reads
//! `voxel_mm` with neither raises by name; any other op takes the identity-affine spacing. Data checks as status: a
//! negative float32 input (code [`NEGATIVE`]), and a degradation op's own codes shifted by
//! [`OP_BASE`]. Params: `[pe_w, θ_0, master_0, θ_1, master_1, ...]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::degrade::{self, Inputs};
use super::super::super::sample::geometry::spacing as spacing_of;
use super::super::project::sim2rank::{Sim2Rank, fresh, geometry_of};
use super::super::stage::StageCtx;
use super::{Call, Plan, build, host_affine, input, meta, same_as};

pub const NEGATIVE: i32 = 1;
/// A degradation op's status code `c` is reported as `OP_BASE + c`.
pub const OP_BASE: i32 = 100;

pub const REASONS: super::Reasons = &[
    (
        NEGATIVE,
        NEGATIVE,
        "input has negative values, so it is not a magnitude image",
    ),
    (
        OP_BASE + 1,
        OP_BASE + 1,
        "the degradation's inverse: the matrix is singular",
    ),
];

/// The text of a code of [`REASONS`] for `who`, whose image a user knows as `image`.
pub(super) fn reason_of(code: i32, file_id: &str, who: &str, image: &str) -> Option<String> {
    match code {
        NEGATIVE => Some(format!(
            "{file_id}: {who}: {image} has negative values, so it is not a magnitude image (a \
             signed normalization ran before this transform?); the degradation returns |x|."
        )),
        c if c > OP_BASE => Some(format!(
            "{file_id}: {who}: inverse: the matrix is singular (op status {})",
            c - OP_BASE
        )),
        _ => None,
    }
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    reason_of(code, m.file_id, "sim2rank_degradation", "input")
        .unwrap_or_else(|| format!("{}: Sim2RankDegradationTransform status {code}", m.file_id))
}

/// The shared stage of a call: every item's options must build the same stage.
pub(crate) fn stage(call: &Call) -> Result<Sim2Rank> {
    let mut all = call.items.iter().map(|o| build::<Sim2Rank>(o.clone()));
    let f = all
        .next()
        .ok_or_else(|| Error::Value(format!("{}: no items", call.name)))??;
    for g in all {
        let g = g?;
        let same = (g.source, &g.axis, g.theta, g.pe_w, &g.options, g.run_seed)
            == (f.source, &f.axis, f.theta, f.pe_w, &f.options, f.run_seed);
        if !same {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share the stage's options",
                call.name
            )));
        }
    }
    Ok(f)
}

/// Item `k`'s spacing of `key`, from its affine as the host's `geometry::spacing` (bitwise); an
/// item without one raises (SliceProfileTransform).
pub(crate) fn affine_spacing(call: &Call, k: usize, key: &str) -> Result<[f64; 3]> {
    let a = host_affine(call, k, key)?.ok_or_else(|| {
        Error::Value(format!(
            "{}: item {k} has no {key}.affine (the host image always has one)",
            call.name
        ))
    })?;
    Ok(spacing_of(&a))
}

/// Item `k`'s `(W, H, D)` spacing from `meta`, `None` when not given.
fn spacing(call: &Call, k: usize) -> Result<Option<[f64; 3]>> {
    let v: Vec<f64> = match meta(call, k, "spacing") {
        None | Some(Meta::None) => return Ok(None),
        Some(Meta::Floats { values, .. }) => values.clone(),
        Some(Meta::List(l) | Meta::Tuple(l)) => l
            .iter()
            .map(|m| match m {
                Meta::Float(f) => Ok(*f),
                Meta::Int(i) => Ok(*i as f64),
                _ => Err(Error::Type("spacing holds a non-number".into())),
            })
            .collect::<Result<_>>()?,
        Some(m) => return Err(Error::Type(format!("spacing must be 3 numbers, got {m:?}"))),
    };
    <[f64; 3]>::try_from(v.as_slice())
        .map(Some)
        .map_err(|_| Error::Value(format!("spacing must be 3 numbers, got {v:?}")))
}

/// Item `k`'s degradation inputs (`voxel_mm`), as the host's `geometry`.
pub(crate) fn inputs(call: &Call, st: &Sim2Rank, k: usize) -> Result<Inputs> {
    let given = match spacing(call, k)? {
        Some(s) => Some(s),
        None => host_affine(call, k, "input")?.map(|a| spacing_of(&a)),
    };
    match given {
        Some(s) => geometry_of(st, s),
        None if degrade::reads_input(st.source, &st.axis, "voxel_mm")? => {
            Err(Error::Unsupported(format!(
                "{}: {} reads voxel_mm, and the device batch carries no affine; pass the \
                 collate's input image dict or each item's spacing (W, H, D) mm in meta",
                call.name, st.axis
            )))
        }
        None => geometry_of(st, [1.0; 3]),
    }
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st = stage(call)?;
    let x = input(call, "input")?;
    if x.shape.len() != 5 {
        return Err(Error::Value(format!(
            "sim2rank_degradation reads a (C, W, H, D) image; input has shape {:?}",
            &x.shape[1..]
        )));
    }
    if !matches!(x.dtype, DType::C64 | DType::F32) {
        return Err(Error::Type(format!(
            "sim2rank_degradation on the plane takes a complex64 or float32 image, not torch.{}",
            x.dtype.name()
        )));
    }
    degrade::pooled(st.source, &st.axis)?;
    let mut params = vec![f64::from(u8::from(st.pe_w))];
    for k in 0..call.items.len() {
        let (theta, master) = fresh(&st, |salt| {
            StageCtx::per_sample_stream_of(
                meta(call, k, "file_id"),
                meta(call, k, "slice_index"),
                salt,
                st.run_seed,
                None,
            )
        })?;
        if st.record && i64::try_from(master).is_err() {
            return Err(Error::Value(format!(
                "sim2rank_degradation: master seed {master} exceeds int64"
            )));
        }
        inputs(call, &st, k)?;
        params.extend([theta, master as f64]);
    }
    Ok(Plan {
        reads: vec!["input".into()],
        outputs: vec![same_as("input", x)],
        status: true,
        params,
        ..Plan::default()
    })
}
