//! `CoilWhitening` on a batch (host: `project::whiten`): each item's ZCA basis of its own
//! `noise_covariance` (`source: scan`) or of the committed one, of the kept block when
//! `coil_keep` is in the batch; every coil image mixed by the complex64 whitener, the complex
//! maps renormalised to unit RSS (`sensitivity` following them), `noise_covariance` the kept
//! identity, `coil_unwhitener` `(B, C, C)` complex64, and the stamp a host value per item.
//!
//! A coil image is a batch tensor of rank 4 or 5 (an image's `(B, C, X, Y[, Z])`) that is not a
//! non-coil key, `sensitivity` or `target_full_coil`. The basis checks are data checks: status
//! per item (see [`REASONS`]); the shape and dtype checks raise here, as the host does.
//! Reads: the coil images, then `sensitivity_complex` when it is not one, `noise_covariance`,
//! `coil_keep`. Params: `[n, coils, maps (-1 none, -2 own read, else its coil index), magnitude
//! (-1 none, 0 real, 1 complex), noise, cov_kind, shared, eps, keep]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::super::project::coils::{
    COIL_KEEP_KEY, FULL_COIL_REFERENCE_KEY, MAGNITUDE_MAPS, MAPS, NOISE,
};
use super::super::project::whiten::{CoilWhitening, STAMP_KEY, UNWHITENER_KEY};
use super::{Call, Output, Plan, batch, built_shared, has, input, same_as};

pub const ASYM: i32 = 1;
pub const NOT_PD: i32 = 2;
pub const CONDITION: i32 = 3;
pub const NONFINITE: i32 = 4;
pub const QL: i32 = 5;
pub const EMPTY: i32 = 6;

pub const REASONS: super::Reasons = &[
    (ASYM, ASYM, "the noise covariance is not Hermitian"),
    (
        NOT_PD,
        NOT_PD,
        "the noise covariance is not positive definite",
    ),
    (
        CONDITION,
        CONDITION,
        "the noise covariance's condition number exceeds 1e6",
    ),
    (
        NONFINITE,
        NONFINITE,
        "the noise covariance holds a non-finite value",
    ),
    (QL, QL, "the covariance eigendecomposition did not converge"),
    (EMPTY, EMPTY, "coil_keep drops every coil"),
];

/// The float kind 0 f32, 1 f64, 2 c64, 3 c128 and the machine epsilon of its precision.
pub(crate) fn kind(what: &str, d: DType) -> Result<(f64, f64)> {
    Ok(match d {
        DType::F32 => (0.0, f32::EPSILON as f64),
        DType::F64 => (1.0, f64::EPSILON),
        DType::C64 => (2.0, f32::EPSILON as f64),
        DType::C128 => (3.0, f64::EPSILON),
        d => {
            return Err(Error::Type(format!(
                "{what} must be float or complex, not {}",
                d.name()
            )));
        }
    })
}

pub fn describe(call: &Call) -> Result<Plan> {
    if has(call, MAGNITUDE_MAPS) && !has(call, MAPS) {
        return Err(Error::Value(format!(
            "coil_whitening found '{MAGNITUDE_MAPS}' without '{MAPS}': a magnitude map cannot be \
             whitened, since |W S| needs the phase of S."
        )));
    }
    let b = batch(call)?;
    let committed = built_shared(call, |s: &CoilWhitening| {
        s.committed.as_ref().map(|v| {
            v.iter()
                .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                .collect::<Vec<u64>>()
        })
    })?;
    let source = built_shared(call, |s: &CoilWhitening| s.source.clone())?;
    let non_coil = built_shared(call, |s: &CoilWhitening| s.non_coil.clone())?;
    let noise = call
        .inputs
        .iter()
        .find(|(k, t)| k == NOISE && t.dtype != DType::Bool);
    let mut plan = Plan::default();
    let (n, cov_kind, eps, shared) = match (&committed, noise) {
        (Some(c), _) => {
            plan.tables = c.iter().flat_map(|v| v.to_le_bytes()).collect();
            let n = ((c.len() / 2) as f64).sqrt().round() as usize;
            (n, 3.0, f64::EPSILON, 1.0)
        }
        (None, Some((_, t))) => {
            let (k, e) = kind("noise_covariance", t.dtype)?;
            let n = ((t.shape[1..].iter().product::<usize>()) as f64)
                .sqrt()
                .round() as usize;
            (n, k, e, 0.0)
        }
        (None, None) => {
            return Err(Error::Value(
                "coil_whitening source: scan needs the scan's noise_covariance in the subject; \
                 the M4Raw loader publishes it when data.coils.whitening.source is scan and \
                 data.noise_covariance_root names the store."
                    .into(),
            ));
        }
    };
    let mut maps = -1.0;
    for (k, t) in call.inputs {
        let image = matches!(t.shape.len(), 4 | 5);
        if !image || non_coil.contains(k) || k == MAGNITUDE_MAPS || k == FULL_COIL_REFERENCE_KEY {
            continue;
        }
        let per = if t.dtype.is_complex() { 1 } else { 2 };
        if t.shape[1] != per * n {
            let mut sh = t.shape[1..].to_vec();
            if sh.len() == 3 {
                sh.push(1);
            }
            let shown: Vec<f64> = sh.iter().map(|&d| d as f64).collect();
            return Err(Error::Value(format!(
                "coil_whitening cannot whiten '{k}': shape {} is not {n} coils ({} channels). \
                 Name it in NON_COIL_KEYS if it is not coil data.",
                pyrepr::tuple(&shown, true),
                per * n
            )));
        }
        if !matches!(t.dtype, DType::F32 | DType::F64 | DType::C64 | DType::C128) {
            return Err(Error::Type(format!(
                "coil data must be float or complex, not {}",
                t.dtype.name()
            )));
        }
        if k == MAPS {
            maps = plan.reads.len() as f64;
        }
        plan.reads.push(k.clone());
        plan.outputs.push(same_as(k, t));
    }
    let coils = plan.reads.len() as f64;
    let mut magnitude = -1.0;
    if has(call, MAPS) {
        let m = input(call, MAPS)?;
        kind("maps", m.dtype)?;
        if maps < 0.0 {
            maps = -2.0;
            plan.reads.push(MAPS.into());
            plan.outputs.push(same_as(MAPS, m));
        }
        if has(call, MAGNITUDE_MAPS) {
            let g = input(call, MAGNITUDE_MAPS)?;
            if g.dtype.is_complex() {
                magnitude = 1.0;
                plan.outputs.push(same_as(MAGNITUDE_MAPS, m));
            } else {
                if !m.dtype.is_complex() {
                    return Err(Error::Type(format!(
                        "maps must be complex, not {}",
                        m.dtype.name()
                    )));
                }
                magnitude = 0.0;
                let dtype = if m.dtype == DType::C128 {
                    DType::F64
                } else {
                    DType::F32
                };
                plan.outputs.push(Output {
                    key: MAGNITUDE_MAPS.into(),
                    shape: m.shape.clone(),
                    dtype,
                });
            }
        }
    }
    let mut has_noise = 0.0;
    if let Some((k, t)) = noise {
        has_noise = 1.0;
        plan.reads.push(k.clone());
        plan.outputs.push(same_as(k, t));
    }
    let keep = has(call, COIL_KEEP_KEY);
    if keep {
        plan.reads.push(COIL_KEEP_KEY.into());
    }
    plan.outputs.push(Output {
        key: UNWHITENER_KEY.into(),
        shape: vec![b, n, n],
        dtype: DType::C64,
    });
    let stamp = Meta::Str(format!("zca;source={source};coils={n}"));
    plan.host = vec![(STAMP_KEY.into(), vec![stamp; b])];
    plan.status = true;
    plan.params = vec![
        n as f64,
        coils,
        maps,
        magnitude,
        has_noise,
        cov_kind,
        shared,
        eps,
        f64::from(u8::from(keep)),
    ];
    Ok(plan)
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    use crate::kernels::linalg::zca::{ill_conditioned, not_positive_definite};
    let (aux, file_id) = (m.aux, m.file_id);
    match code {
        ASYM => format!(
            "{file_id}: cov is not Hermitian; a noise covariance must equal its conjugate \
             transpose."
        ),
        NOT_PD => format!("{file_id}: {}", not_positive_definite(aux[0])),
        CONDITION => format!(
            "{file_id}: {}",
            ill_conditioned(aux[0], crate::transforms::project::whiten::MAX_CONDITION)
        ),
        NONFINITE => format!("{file_id}: eigh: the matrix holds a non-finite value"),
        QL => format!("{file_id}: eigh: QL iteration did not converge"),
        EMPTY => format!("{file_id}: keep drops every coil"),
        c => format!("{file_id}: CoilWhitening status {c}"),
    }
}
