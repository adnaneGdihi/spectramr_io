//! `ESPIRiTSensitivityTransform` on a batch (host: `project::espirit_run`), against the host's
//! default Rust backend (the `mkl` backend moves the maps by design). Per item and slice of the
//! first listed k-space `(B, C, H, W[, D])` (complex, or interleaved real pairs): the coil maps
//! `sensitivity_complex` (complex64; complex128 when the k-space is float64), their magnitude
//! `sensitivity`, the ACS sampled fraction `(B,)` and the calibration source (host). Published
//! maps (item meta `coil_maps_source`) are only checked, as the host. The map cache, in
//! memory or on disk, changes no value, so the device path does not consult it.
//! Tables: the row then column twiddles (complex float64), as the host computes them.
//! Params: `[c, h, w, d, k, kind, rows.start, rows.len, cols.start, cols.len, et, wide,
//! sigma^2, max_keep, phase_ref_coil]`.

use super::super::super::coils::calibrated::ESPIRIT_SIGMA;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::alloc;
use super::super::super::kernels::math::axis::centred;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::super::project::coils::MAPS;
use super::super::project::espirit_stage::EspiritSensitivity;
use super::eigh_status;
use super::{Call, Output, Plan, batch, built_shared, has, image5, input, like, meta};
use std::ops::Range;

const NONFINITE: i32 = eigh_status::NONFINITE;
const QL: i32 = eigh_status::QL;
pub const REASONS: super::Reasons = &[
    (
        NONFINITE,
        NONFINITE,
        "a calibration or pixel matrix holds a non-finite value",
    ),
    (QL, QL, "a pixel eigendecomposition did not converge"),
];

fn opts(s: &EspiritSensitivity) -> (usize, usize, u64, Vec<String>, bool) {
    (
        s.acs_size,
        s.kernel_size,
        s.eigen_threshold.to_bits(),
        s.keys.clone(),
        s.strict,
    )
}

fn published(call: &Call, declared: &str, key: Option<&str>) -> Result<Plan> {
    let maps = input(call, MAPS)?;
    for k in 0..batch(call)? {
        let stamp = meta(call, k, "coil_maps_calibration");
        if !matches!(stamp, Some(Meta::Str(t)) if t == declared) {
            let show = |m: Option<&Meta>| match m {
                Some(Meta::Str(t)) => pyrepr::string(t),
                _ => "None".into(),
            };
            return Err(Error::Value(format!(
                "espirit_sensitivity declares {declared} but the loader's maps ({}) were \
                 estimated with {}. Align the transform's kwargs with the precompute, or re-run it.",
                show(meta(call, k, "coil_maps_source")),
                show(stamp)
            )));
        }
    }
    if let Some(key) = key {
        let x = input(call, key)?;
        let sh = &x.shape[1..];
        let coils = if x.dtype.is_complex() {
            sh[0]
        } else {
            sh[0] / 2
        };
        let want: Vec<usize> = [&[coils][..], &sh[1..]].concat();
        if want != maps.shape[1..] {
            let f = |s: &[usize]| s.iter().map(|&v| v as f64).collect::<Vec<_>>();
            return Err(Error::Value(format!(
                "published maps {} do not describe the k-space {} (coil count or matrix size).",
                pyrepr::tuple(&f(&maps.shape[1..]), true),
                pyrepr::tuple(&f(sh), true)
            )));
        }
    }
    Ok(Plan::default())
}

pub fn describe(call: &Call) -> Result<Plan> {
    let b = batch(call)?;
    let (acs, k, et, keys, strict) = built_shared(call, opts)?;
    let et = f64::from_bits(et);
    let source = keys.iter().find(|n| has(call, n)).cloned();
    // The host branches on `coil_maps_source`; a batch that holds maps but not that entry cannot
    // tell published maps from ones to re-estimate, so it raises rather than re-estimating.
    if has(call, MAPS) && (0..b).any(|i| meta(call, i, "coil_maps_source").is_none()) {
        return Err(Error::Value(format!(
            "ESPIRiTSensitivityTransform: the batch holds {MAPS:?} but no coil_maps_source; the \
             host decides on it whether the maps are published (checked) or re-estimated. Carry \
             coil_maps_source (None for maps to re-estimate)."
        )));
    }
    let sources: Vec<bool> = (0..b)
        .map(|i| !matches!(meta(call, i, "coil_maps_source"), None | Some(Meta::None)))
        .collect();
    if has(call, MAPS) && sources.iter().any(|&p| p) {
        if !sources.iter().all(|&p| p) {
            return Err(Error::Unsupported(
                "ESPIRiTSensitivityTransform: a device call holds published and estimated maps \
                 together; split the batch"
                    .into(),
            ));
        }
        let declared = format!(
            "acs_size={acs};kernel_size={k};eigen_threshold={}",
            pyrepr::float(et)
        );
        return published(call, &declared, source.as_deref());
    }
    let Some(source) = source else {
        if !strict {
            return Ok(Plan::default());
        }
        let mut names: Vec<&str> = call.inputs.iter().map(|(n, _)| n.as_str()).collect();
        names.sort_unstable();
        return Err(Error::Value(format!(
            "espirit_sensitivity found no k-space to calibrate from (looked for {}, subject has \
             {}). Returning the subject unchanged would leave a consumer's maps absent with no \
             error, so this raises; pass strict=False to opt out deliberately.",
            pyrepr::list(&keys),
            pyrepr::list(&names)
        )));
    };
    let x = input(call, &source)?;
    let [_, ch, h, w, _] = image5(call.name, &source, x)?;
    let (kind, c, wide) = match x.dtype {
        DType::C64 => (0, ch, false),
        DType::C128 => (1, ch, true),
        DType::F32 | DType::F64 if !ch.is_multiple_of(2) => {
            return Err(Error::Value(format!(
                "espirit_sensitivity needs complex or real/imag-interleaved coil k-space, got {ch} \
                 channels. An odd count means the coils were already combined, and ESPIRiT has no \
                 array left to calibrate."
            )));
        }
        DType::F32 => (2, ch / 2, false),
        DType::F64 => (3, ch / 2, true),
        t => {
            return Err(Error::Type(format!(
                "espirit_sensitivity reads complex or float k-space, not {}",
                t.name()
            )));
        }
    };
    let mut shape = x.shape.clone();
    shape[1] = c;
    let window = (centred(h, acs), centred(w, acs));
    let p = estimate_plan(&source, shape, (kind, wide), window, k, et)?;
    Ok(Plan {
        host: vec![(
            "espirit_calibration_source".into(),
            vec![Meta::Str(source.clone()); b],
        )],
        like: vec![
            like(MAPS, &source, "intensity"),
            like("sensitivity", &source, "intensity"),
        ],
        ..p
    })
}

/// The kernels' plan of one estimate from the k-space `source`, its ACS window `(rows, cols)`:
/// `shape` is the maps' `(B, C, H, W, D)`, `kind` the source's element form (0 c8, 1 c16, 2 pairs
/// f4, 3 pairs f8). The stage's settings; the raw maps overwrite `params[12..15]`.
pub fn estimate_plan(
    source: &str,
    shape: Vec<usize>,
    (kind, wide): (u32, bool),
    (rows, cols): (Range<usize>, Range<usize>),
    k: usize,
    et: f64,
) -> Result<Plan> {
    let [b, c, h, w, d] = <[usize; 5]>::try_from(shape.as_slice())
        .map_err(|_| Error::Value(format!("maps are (B, C, H, W, D), got {shape:?}")))?;
    let probe = EspiritSensitivity {
        acs_size: rows.len(),
        kernel_size: k,
        eigen_threshold: et,
        keys: Vec::new(),
        strict: true,
        cache: None,
    };
    probe.refuse_acs(c, (h, w), (rows.len(), cols.len()))?;
    let span = k
        .checked_mul(2)
        .ok_or_else(|| Error::Memory(format!("ESPIRiTSensitivityTransform: kernel_size {k}")))?
        - 1;
    let off = k as isize - 1;
    let tw = |q: usize, n: usize, dd: usize| {
        let t = -2.0
            * std::f64::consts::PI
            * ((q as isize - (n / 2) as isize) * (dd as isize - off)) as f64
            / n as f64;
        [t.cos(), t.sin()]
    };
    let op = "ESPIRiTSensitivityTransform";
    let n = alloc::elems(&[h + w, span, 16], op, "kernel_size")?;
    let mut tables = alloc::try_vec(n, 0u8, op, "kernel_size")?;
    tables.clear();
    for (q, n) in (0..h).map(|q| (q, h)).chain((0..w).map(|q| (q, w))) {
        for dd in 0..span {
            for v in tw(q, n, dd) {
                tables.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let (mt, at) = if wide {
        (DType::C128, DType::F64)
    } else {
        (DType::C64, DType::F32)
    };
    let out = |key: &str, dtype| Output {
        key: key.into(),
        shape: shape.clone(),
        dtype,
    };
    Ok(Plan {
        reads: vec![source.to_owned()],
        outputs: vec![
            out(MAPS, mt),
            out("sensitivity", at),
            Output {
                key: "espirit_acs_sampled_fraction".into(),
                shape: vec![b],
                dtype: DType::F32,
            },
        ],
        tables,
        status: true,
        params: vec![
            c as f64,
            h as f64,
            w as f64,
            d as f64,
            k as f64,
            f64::from(kind),
            rows.start as f64,
            rows.len() as f64,
            cols.start as f64,
            cols.len() as f64,
            et,
            f64::from(u8::from(wide)),
            ESPIRIT_SIGMA * ESPIRIT_SIGMA,
            f64::from(u32::MAX),
            0.0,
        ],
        ..Plan::default()
    })
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    eigh_status::message(code, 0, "ESPIRiTSensitivityTransform", m.file_id)
}
