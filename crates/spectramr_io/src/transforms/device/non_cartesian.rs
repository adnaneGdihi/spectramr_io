//! `NonCartesianSimulationTransform` on the device: `input` `(B, C, H, W, D)` (its magnitude, as the
//! host's `.float()`) becomes `|A^H W (A x + n)|` on the trajectory of the stage's pattern
//! (`project::non_cartesian::trajectory`, the host's one rule, uploaded as a table), with
//! `measured_kspace` `(B, D, C, M)` complex64, `trajectory` `(B, 2, M)`, `dcf` `(B, M)` and, when the
//! batch has none, `target` (a copy of `input`). The NUFFT is the device NUFFT
//! (`backend::cuda::nufft`, the sorted spread); the noise is the item's stage stream at the
//! host's counters (`seeds`), drawn only when `enable_noise` and `noise_level > 0`.
//!
//! Tables: the trajectory `(2, M)` then the DCF `(M,)`, float32. Params: `[M, noise_level, noise]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::args::Res;
use super::super::project::non_cartesian::{NAME, NonCartesian, trajectory};
use super::{Call, Output, Plan, build_with, has, input, same_as};

/// Item `k`'s resources (none when the call carries no resource list).
pub(crate) fn res_of<'a>(call: &'a Call, k: usize) -> &'a [(String, Res)] {
    call.res.get(k).map_or(&[], |v| v.as_slice())
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {NAME} status {code}")
}

/// The stage of item `k` (each item builds its own; the call's share their options).
pub(crate) fn stage(call: &Call, k: usize) -> Result<NonCartesian> {
    let o = call
        .items
        .get(k)
        .ok_or_else(|| Error::Value(format!("{NAME}: no item {k}")))?;
    build_with::<NonCartesian>(o.clone(), res_of(call, k))
}

/// `[b, c, h, w, d]` of `input`.
pub(crate) fn dims(call: &Call) -> Result<[usize; 5]> {
    let x = input(call, "input")?;
    let s = &x.shape;
    if s.len() != 5 {
        return Err(Error::Value(format!(
            "{NAME} reads a (C, H, W, D) image; input has shape {:?}",
            s.get(1..).unwrap_or(&[])
        )));
    }
    if !matches!(x.dtype, DType::F32 | DType::F64 | DType::C64 | DType::C128) {
        return Err(Error::Unsupported(format!(
            "{NAME} on the device takes a float32, float64, complex64 or complex128 input, not {}",
            x.dtype.name()
        )));
    }
    Ok([s[0], s[1], s[2], s[3], s[4]])
}

pub fn describe(call: &Call) -> Result<Plan> {
    if !has(call, "input") {
        return Ok(Plan::default());
    }
    let [b, c, h, w, d] = dims(call)?;
    let st = stage(call, 0)?;
    for k in 1..call.items.len() {
        let g = stage(call, k)?;
        let same = (
            g.acquisitions.pattern,
            g.acquisitions.acceleration,
            g.im_size,
        ) == (
            st.acquisitions.pattern,
            st.acquisitions.acceleration,
            st.im_size,
        ) && (g.enable_noise, g.noise_level) == (st.enable_noise, st.noise_level);
        if !same {
            return Err(Error::Unsupported(format!(
                "{NAME}: the items of one device call must share the stage's options"
            )));
        }
    }
    if let Some((a, bb)) = st.im_size
        && (a, bb) != (h as i64, w as i64)
    {
        return Err(Error::Value(format!(
            "{NAME} im_size=({a}, {bb}) does not match the image grid ({h}, {w}); the trajectory \
             follows the image, so the knob would be ignored."
        )));
    }
    let (k, dcf) = trajectory(st.acquisitions.pattern, st.acquisitions.acceleration, h, w)?;
    let m = k.kx.len();
    let noise = st.enable_noise && st.noise_level > 0.0;
    if noise && call.seeds.is_none_or(|s| s.len() < b) {
        return Err(Error::Value(format!(
            "{NAME}: the device noise needs the items' stream keys (seeds)"
        )));
    }
    let mut tables = Vec::with_capacity(12 * m);
    for v in k.kx.iter().chain(&k.ky).chain(&dcf) {
        tables.extend_from_slice(&v.to_ne_bytes());
    }
    let x = input(call, "input")?;
    let out = |key: &str, shape: Vec<usize>, dtype| Output {
        key: key.into(),
        shape,
        dtype,
    };
    let mut outputs = vec![
        out("input", vec![b, c, h, w, d], DType::F32),
        out("measured_kspace", vec![b, d, c, m], DType::C64),
        out("trajectory", vec![b, 2, m], DType::F32),
        out("dcf", vec![b, m], DType::F32),
    ];
    let mut likes = Vec::new();
    if !has(call, "target") {
        outputs.push(same_as("target", x));
        likes.push(super::like("target", "input", ""));
    }
    Ok(Plan {
        reads: vec!["input".into()],
        outputs,
        tables,
        params: vec![m as f64, st.noise_level, f64::from(u8::from(noise))],
        like: likes,
        ..Plan::default()
    })
}
