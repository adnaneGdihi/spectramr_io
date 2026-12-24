//! `SVDCoilCompressionOnInput` on a batch (host: `project::compress`): per item and slice the
//! basis of `input` (else `kspace`) over the centred calibration band, then every coil image
//! `(B, C, H, W[, S])` compressed to `(B, K, H, W[, S])` (interleaved real: `2C` to `2K`
//! channels). With `K` not below the coil count only the stamp is written, as the host.
//! The eigendecomposition's two failures are data checks (status); everything else raises here.
//! Params: `[c, k, svd, single, pairs, band_start, band_width, h * w, slices, fit_read]`.

use super::super::super::coils::compress::{Solver, band};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::super::project::coils::MAPS;
use super::super::project::compress::{STAMP_KEY, SvdCompression, stamp};
use super::eigh_status;
use super::{Call, Output, Plan, TensorDesc, batch, built_shared, has, image_kind, image5, input};

const NONFINITE: i32 = eigh_status::SHIFT + eigh_status::NONFINITE;
const QL: i32 = eigh_status::SHIFT + eigh_status::QL;
pub const REASONS: super::Reasons = &[
    (
        NONFINITE,
        NONFINITE,
        "a slice's coil Gram holds a non-finite value",
    ),
    (QL, QL, "a slice's Gram eigendecomposition did not converge"),
];
const PHYSICAL: [&str; 3] = [MAPS, "sensitivity", "noise_covariance"];

fn is_image(t: &TensorDesc) -> bool {
    matches!(t.shape.len(), 4 | 5)
}

pub fn describe(call: &Call) -> Result<Plan> {
    let b = batch(call)?;
    let k = built_shared(call, |s: &SvdCompression| s.k)?;
    let lines = built_shared(call, |s: &SvdCompression| s.lines)?;
    let solver = built_shared(call, |s: &SvdCompression| s.solver)?;
    let non_coil = built_shared(call, |s: &SvdCompression| s.non_coil.clone())?;
    let Some(fit) = ["input", "kspace"].into_iter().find(|k| has(call, k)) else {
        let names: Vec<&str> = (call.inputs.iter())
            .filter(|(_, t)| is_image(t))
            .map(|(n, _)| n.as_str())
            .collect();
        return Err(Error::Value(format!(
            "svd_coil_compression fits its basis on one of ('input', 'kspace') and the subject \
             has neither; present keys: {}.",
            pyrepr::list(&names)
        )));
    };
    let physical: Vec<&str> = PHYSICAL.into_iter().filter(|k| has(call, k)).collect();
    if !physical.is_empty() {
        return Err(Error::Value(format!(
            "svd_coil_compression found {}, which describe the physical coils and would not match \
             the compressed array. A virtual-coil arm declares no coil maps (data.coil_maps_root, \
             espirit_sensitivity).",
            pyrepr::list(&physical)
        )));
    }
    let x = input(call, fit)?;
    let [_, ch, h, w, s] = image5(call.name, fit, x)?;
    let complex = x.dtype.is_complex();
    let c = if complex { ch } else { ch / 2 };
    let observed = built_shared(call, |s: &SvdCompression| s.observed)?;
    let stamp = stamp(k, lines, observed.then_some((fit, c)));
    let mut plan = Plan {
        host: vec![(STAMP_KEY.into(), vec![Meta::Str(stamp); b])],
        ..Plan::default()
    };
    if k >= c {
        return Ok(plan);
    }
    if !complex && !ch.is_multiple_of(2) {
        let shown: Vec<f64> = [s, ch, h, w].iter().map(|&d| d as f64).collect();
        return Err(Error::Value(format!(
            "Unsupported tensor layout for coil compression: shape={}, dtype=torch.{}",
            pyrepr::tuple(&shown, true),
            x.dtype.name()
        )));
    }
    let single = match x.dtype {
        DType::C64 | DType::F32 => true,
        DType::C128 | DType::F64 => false,
        d => {
            return Err(Error::Type(format!(
                "svd_coil_compression needs float or complex data, not {}",
                d.name()
            )));
        }
    };
    if k == 0 || lines == Some(0) {
        return Err(Error::Value(
            "num_virtual_coils and calibration_lines must be >= 1".into(),
        ));
    }
    let per = if complex { 1 } else { 2 };
    // Beside the collate's image dicts, a bare tensor (a mask) is no image, as on the host.
    let dicts = (call.inputs.iter()).any(|(n, _)| image_kind(call, 0, n).is_some());
    for (name, t) in call.inputs {
        let bare = dicts && image_kind(call, 0, name).is_none();
        if bare || !is_image(t) || non_coil.contains(name) {
            continue;
        }
        if name == "target" && t.shape[1] == 1 && ch > 1 {
            continue;
        }
        let d = image5(call.name, name, t)?;
        if d[1] == ch && t.dtype != x.dtype {
            return Err(Error::Type(format!(
                "svd_coil_compression compresses images of the fit image's dtype ({}); '{name}' \
                 is {}",
                x.dtype.name(),
                t.dtype.name()
            )));
        }
        if d[1] != ch || d[4] != s {
            let shown: Vec<f64> = [d[1], d[2], d[3], d[4]].iter().map(|&v| v as f64).collect();
            return Err(Error::Value(format!(
                "svd_coil_compression cannot compress '{name}': it has shape {}, not the {ch} \
                 channels of the fit image. Name it in NON_COIL_KEYS or PHYSICAL_COIL_KEYS if it \
                 is not coil data.",
                pyrepr::tuple(&shown, true)
            )));
        }
        let mut shape = t.shape.clone();
        shape[1] = per * k;
        plan.reads.push(name.clone());
        plan.outputs.push(Output {
            key: name.clone(),
            shape,
            dtype: t.dtype,
        });
    }
    // A non-coil fit image is read for the basis only.
    let fit_at = match plan.reads.iter().position(|r| r == fit) {
        Some(i) => i,
        None => {
            plan.reads.push(fit.into());
            plan.reads.len() - 1
        }
    };
    let cols = band(h, w, lines);
    plan.status = true;
    plan.params = vec![
        c as f64,
        k as f64,
        f64::from(u8::from(solver == Solver::Svd)),
        f64::from(u8::from(single)),
        f64::from(u8::from(!complex)),
        cols.start as f64,
        cols.len() as f64,
        (h * w) as f64,
        s as f64,
        fit_at as f64,
    ];
    Ok(plan)
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    eigh_status::message(
        code,
        eigh_status::SHIFT,
        "SVDCoilCompressionOnInput",
        file_id,
    )
}
