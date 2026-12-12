//! `DigitalTwinDegradation` on the device: the k-space key (`kspace_raw`, else `kspace`), float32
//! Re/Im coils `(B, 2C, W, H, D)`, goes centred `ifft2c` to each item's canonical
//! `(D, C, PE, RO)` image, one planned device twin call per item at its own master seed
//! (`backend::cuda::degrade::apply_twin_plan`, the 14 stages of L9a/L9b), `fft2c`, and lands as
//! `input`; `target` is a copy of the k-space when the batch has none.
//!
//! The master seeds are the host's (`project::digital_twin::master_of`) from each item's
//! `file_id` and `slice_index`. A padded slice's `acquired_extent` `(ox, oy, oz, nx, ny, nz)` comes
//! from `meta` (a device tensor would need a host read, so one in the batch without meta raises);
//! the twin then runs on the native window and the rest of the grid is zero, as the host's. The
//! refusals are the host's own (`DigitalTwin::window`). Params: `[pe_w, then per item master, o_pe,
//! o_ro, n_pe, n_ro]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::project::digital_twin::{DigitalTwin, EXTENT, MASTER, extent_region, master_of};
use super::super::stage::StageCtx;
use super::{Call, Plan, build, has, input, meta, same_as};

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: DigitalTwinDegradation status {code}")
}

/// The batch key the twin reads.
pub(crate) fn key(call: &Call) -> Result<&'static str> {
    ["kspace_raw", "kspace"]
        .into_iter()
        .find(|k| has(call, k))
        .ok_or_else(|| {
            Error::Value(
                "DigitalTwinDegradation found no acquisition to corrupt: it reads 'kspace_raw' or \
                 'kspace'. Serve a dataset that emits k-space, or turn \
                 physics.digital_twin.apply_as_transform off."
                    .into(),
            )
        })
}

/// The shared stage of a call.
pub(crate) fn stage(call: &Call) -> Result<DigitalTwin> {
    let mut all = call.items.iter().map(|o| build::<DigitalTwin>(o.clone()));
    let f = all
        .next()
        .ok_or_else(|| Error::Value(format!("{}: no items", call.name)))??;
    for g in all {
        let g = g?;
        let same = (g.pe_w, &g.plan.stages, &g.plan.levels, g.run_seed)
            == (f.pe_w, &f.plan.stages, &f.plan.levels, f.run_seed);
        if !same {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share the stage's options",
                call.name
            )));
        }
    }
    Ok(f)
}

/// Item `k`'s stamped extent from `meta`, `None` when not stamped.
fn extent(call: &Call, k: usize) -> Result<Option<Vec<i64>>> {
    match meta(call, k, EXTENT) {
        None | Some(Meta::None) => {
            if has(call, EXTENT) {
                return Err(Error::Unsupported(format!(
                    "{}: '{EXTENT}' is a device tensor, and reading it would wait for the device; \
                     pass each item's extent in meta",
                    call.name
                )));
            }
            Ok(None)
        }
        Some(Meta::List(l) | Meta::Tuple(l)) => l
            .iter()
            .map(|m| match m {
                Meta::Int(i) => Ok(*i),
                m => Err(Error::Type(format!("'{EXTENT}' holds {m:?}, not an int"))),
            })
            .collect::<Result<Vec<_>>>()
            .map(Some),
        Some(m) => Err(Error::Type(format!("'{EXTENT}' must be 6 ints, got {m:?}"))),
    }
}

/// `[c, w, h, d]` of the complex coils of `(B, 2C, W, H, D)` and the canonical `(PE, RO)`.
pub(crate) fn dims(call: &Call, pe_w: bool) -> Result<([usize; 4], [usize; 2])> {
    let x = input(call, key(call)?)?;
    let s = &x.shape;
    if s.len() != 5 || x.dtype != DType::F32 || s[1] % 2 != 0 {
        return Err(Error::Value(format!(
            "DigitalTwinDegradation expects float32 Re/Im coils (C, W, H, D) with even C; got {} \
             of shape {:?}",
            x.dtype.name(),
            s.get(1..).unwrap_or(&[])
        )));
    }
    let (w, h) = (s[2], s[3]);
    Ok(([s[1] / 2, w, h, s[4]], if pe_w { [w, h] } else { [h, w] }))
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st = stage(call)?;
    let key = key(call)?;
    let (_, grid) = dims(call, st.pe_w)?;
    let x = input(call, key)?;
    let mut params = vec![f64::from(u8::from(st.pe_w))];
    for k in 0..call.items.len() {
        let stream = StageCtx::per_sample_stream_of(
            meta(call, k, "file_id"),
            meta(call, k, "slice_index"),
            MASTER,
            st.run_seed,
            None,
        )?;
        let master = master_of(&stream)?;
        let r = extent(call, k)?
            .map(|v| extent_region(&v, st.pe_w))
            .transpose()?;
        let (o, n) = st.window(r, grid)?.unwrap_or(([0, 0], grid));
        params.extend([
            master as f64,
            o[0] as f64,
            o[1] as f64,
            n[0] as f64,
            n[1] as f64,
        ]);
    }
    let mut outputs = vec![super::Output {
        key: "input".into(),
        shape: x.shape.clone(),
        dtype: x.dtype,
    }];
    // The host makes both as new intensity images on the source's affine.
    let mut likes = vec![super::like("input", key, "intensity")];
    if !has(call, "target") {
        outputs.push(same_as("target", x));
        likes.push(super::like("target", key, "intensity"));
    }
    Ok(Plan {
        reads: vec![key.into()],
        outputs,
        params,
        like: likes,
        ..Plan::default()
    })
}
