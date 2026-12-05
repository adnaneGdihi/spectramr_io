//! `plane_project_check`: the project shells' construction-time validation, so a bad knob raises
//! where and as the owner's constructor raises it (messages print the value as given), and an
//! unknown option name is refused.

use super::stage_args::int;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

const KSPACE_KNOBS: [&str; 7] = [
    "percentile",
    "eps",
    "log_scaling",
    "center_fraction",
    "scale_domain",
    "phase_encode_axis",
    "scale_reference",
];

/// `KSpaceNormalizationSpec.__post_init__` (`normalization.py:731`), with its messages.
fn kspace_spec(o: &Bound<'_, PyDict>) -> PyResult<()> {
    let py = o.py();
    let one_of = |k: &str, valid: &[&str]| -> PyResult<String> {
        let v = get(o, k)?;
        let s = v
            .extract::<String>()
            .ok()
            .filter(|s| valid.contains(&s.as_str()));
        s.ok_or_else(|| {
            let shown: Vec<String> = valid.iter().map(|v| format!("'{v}'")).collect();
            let r = v.repr().map(|r| r.to_string()).unwrap_or_default();
            PyValueError::new_err(format!(
                "[KSpaceNormalizationSpec] Unknown {k}={r}. Valid: [{}].",
                shown.join(", ")
            ))
        })
    };
    one_of("scale_reference", &["target", "input"])?;
    let domain = one_of("scale_domain", &["kspace", "image", "acs", "acs_window"])?;
    let cf = get(o, "center_fraction")?;
    let cf_ok = !cf.is_none() && cf.gt(0.0)? && cf.le(1.0)?;
    if (domain == "acs" || domain == "acs_window") && !cf_ok {
        return Err(PyValueError::new_err(format!(
            "[KSpaceNormalizationSpec] scale_domain='{domain}' reads a centred calibration \
             region of center_fraction and needs a fraction in (0, 1]; got {}.",
            cf.repr()?
        )));
    }
    let pe = get(o, "phase_encode_axis")?;
    let allowed = pyo3::types::PyTuple::new(py, [-1i64, -2])?;
    if domain == "acs" && !allowed.contains(&pe)? {
        return Err(PyValueError::new_err(format!(
            "[KSpaceNormalizationSpec] scale_domain='acs' reads a band of phase-encode lines \
             and needs data.acquisition.phase_encode_axis (-1 or -2); got {}. Measure it with \
             scripts/physics/measure_phase_encode_axis.py (#2160).",
            pe.repr()?
        )));
    }
    Ok(())
}

/// `EVAL_KEEP_REFERENCES` (`data.coils.eval_keep_reference`).
const EVAL_KEEP_REFERENCES: [&str; 2] = ["full", "subset"];

fn knobs<'py>(kind: &str, given: &Bound<'py, PyDict>, allowed: &[&str]) -> PyResult<()> {
    for k in given.keys() {
        let k: String = k.extract()?;
        if !allowed.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{kind} has no option {k:?}; its options are {allowed:?}"
            )));
        }
    }
    Ok(())
}

fn get<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?
        .ok_or_else(|| PyKeyError::new_err(k.to_owned()))
}

/// The owner constructor's checks of `kind`'s `options` (unknown options refused).
#[pyfunction]
fn plane_project_check(kind: &str, options: &Bound<'_, PyDict>) -> PyResult<()> {
    let builtins = options.py().import("builtins")?;
    match kind {
        "AcquiredMeasurement" => {
            knobs(kind, options, &["phase_encode_axis"])?;
            let pe = get(options, "phase_encode_axis")?;
            if !pyo3::types::PyTuple::new(options.py(), [-1i64, -2])?.contains(&pe)? {
                return Err(PyValueError::new_err(format!(
                    "input_sampling='acquired' with data.coils.keep_measurement reads the mask \
                     off the file along the phase-encode axis; declare \
                     data.acquisition.phase_encode_axis (-1 or -2), got {}.",
                    pe.repr()?
                )));
            }
        }
        "CoilDropout" => {
            knobs(kind, options, &["probability", "min_coils"])?;
            let (p, m) = (get(options, "probability")?, get(options, "min_coils")?);
            let pf: f64 = builtins.getattr("float")?.call1((&p,))?.extract()?;
            if !(0.0..1.0).contains(&pf) {
                return Err(PyValueError::new_err(format!(
                    "coil_dropout probability must be in [0, 1), got {}.",
                    p.str()?
                )));
            }
            if int(&m)? < 1 {
                return Err(PyValueError::new_err(format!(
                    "coil_dropout min_coils must be >= 1, got {}.",
                    m.str()?
                )));
            }
        }
        "CoilSubset" => {
            knobs(kind, options, &["keep", "reference"])?;
            let keep = get(options, "keep")?;
            let indices: Vec<i64> = keep
                .try_iter()?
                .map(|i| int(&i?))
                .collect::<PyResult<_>>()?;
            let unique = indices
                .iter()
                .enumerate()
                .all(|(i, v)| !indices[..i].contains(v));
            if indices.is_empty() || indices.iter().any(|&i| i < 0) || !unique {
                let shown = builtins.getattr("list")?.call1((&keep,))?;
                return Err(PyValueError::new_err(format!(
                    "coil_subset keep must be unique indices >= 0, got {}.",
                    shown.str()?
                )));
            }
            let reference = get(options, "reference")?;
            let known = match reference.extract::<String>() {
                Ok(r) => EVAL_KEEP_REFERENCES.contains(&r.as_str()),
                Err(_) => false,
            };
            if !known {
                return Err(PyValueError::new_err(format!(
                    "coil_subset reference must be one of ['full', 'subset'], got {}.",
                    reference.repr()?
                )));
            }
        }
        "CoilWhitening" => {
            knobs(kind, options, &["source", "dataset_type", "m4raw"])?;
            let source = get(options, "source")?;
            let s: Option<String> = source.extract().ok();
            if !matches!(s.as_deref(), Some("committed" | "scan")) {
                return Err(PyValueError::new_err(format!(
                    "coil_whitening source must be one of ['committed', 'scan'], got {}.",
                    source.repr()?
                )));
            }
            let dataset = get(options, "dataset_type")?;
            let m4raw = get(options, "m4raw")?;
            if s.as_deref() == Some("committed") && !m4raw.contains(&dataset)? {
                return Err(PyValueError::new_err(format!(
                    "data.coils.whitening.source: committed whitens with the M4Raw noise \
                     covariance; data.dataset_type is {}, not one of {}. Use source: scan with a \
                     noise_covariance store.",
                    dataset.repr()?,
                    m4raw.repr()?
                )));
            }
        }
        "CoilCombineTransform" => {
            knobs(
                kind,
                options,
                &["method", "keys", "sensitivity_key", "channel_groups"],
            )?;
            let groups = get(options, "channel_groups")?;
            let method = get(options, "method")?;
            if groups.lt(1)? {
                return Err(PyValueError::new_err(format!(
                    "channel_groups must be >= 1, got {}.",
                    groups.str()?
                )));
            }
            if groups.gt(1)? && method.extract::<String>().ok().as_deref() != Some("rss_image") {
                return Err(PyValueError::new_err(format!(
                    "channel_groups={} is implemented for method='rss_image' only, got method={}.",
                    groups.str()?,
                    method.repr()?
                )));
            }
        }
        "KSpaceNormalizationTransform" => {
            knobs(kind, options, &KSPACE_KNOBS)?;
            kspace_spec(options)?;
        }
        "NoiseGateTransform" => {
            if !get(options, "keys")?.is_truthy()? {
                return Err(PyValueError::new_err(
                    "NoiseGateTransform needs at least one image key to gate.",
                ));
            }
        }
        "PhysicsSynchronization" => {
            knobs(kind, options, &["source_key", "kspace_key", "fft_norm"])?;
            let norm = get(options, "fft_norm")?;
            if !norm.eq("ortho")? {
                return Err(PyValueError::new_err(format!(
                    "PhysicsSynchronization.fft_norm must be 'ortho' — fft2c from \
                     infrastructure.physics.fft_ops is always ortho-normalised; got {}. \
                     (CLAUDE.md pitfall #15)",
                    norm.repr()?
                )));
            }
            if !get(options, "source_key")?.is_truthy()? {
                return Err(PyValueError::new_err(
                    "PhysicsSynchronization needs an explicit source_key.",
                ));
            }
        }
        "RetrospectiveImageUndersampling" => {
            let r = get(options, "acceleration")?;
            if r.lt(1.0)? {
                return Err(PyValueError::new_err(format!(
                    "acceleration must be >= 1, got {}",
                    r.str()?
                )));
            }
            let cf = get(options, "center_fraction")?;
            if !(cf.gt(0.0)? && cf.le(1.0)?) {
                return Err(PyValueError::new_err(format!(
                    "center_fraction must be in (0, 1], got {}",
                    cf.str()?
                )));
            }
        }
        "ScoutAcquisitionTransform" => {
            knobs(kind, options, &["scout_resolution", "domain"])?;
            let domain = get(options, "domain")?;
            if !(domain.eq("kspace")? || domain.eq("image")?) {
                return Err(PyValueError::new_err(format!(
                    "domain must be 'kspace' or 'image'; got {}",
                    domain.repr()?
                )));
            }
            let res = get(options, "scout_resolution")?;
            if res
                .try_iter()?
                .any(|v| v.and_then(|v| v.le(0)).unwrap_or(true))
            {
                return Err(PyValueError::new_err(format!(
                    "scout_resolution components must be > 0; got {}",
                    res.str()?
                )));
            }
        }
        "SVDCoilCompressionOnInput" => {
            knobs(
                kind,
                options,
                &["num_virtual_coils", "calibration_lines", "basis_solver"],
            )?;
            let solver = get(options, "basis_solver")?;
            let s: Option<String> = solver.extract().ok();
            if !matches!(s.as_deref(), Some("svd" | "eigh")) {
                return Err(PyValueError::new_err(format!(
                    "basis_solver must be one of ('svd', 'eigh'), got {}.",
                    solver.repr()?
                )));
            }
            let k = get(options, "num_virtual_coils")?;
            if int(&k)? < 1 {
                return Err(PyValueError::new_err(format!(
                    "num_virtual_coils must be >= 1, got {}.",
                    k.repr()?
                )));
            }
            let lines = get(options, "calibration_lines")?;
            if !lines.is_none() && int(&lines)? < 1 {
                return Err(PyValueError::new_err(format!(
                    "calibration_lines must be >= 1 or None, got {}.",
                    lines.repr()?
                )));
            }
        }
        other => {
            return Err(PyKeyError::new_err(format!(
                "no project stage checks options for {other:?}"
            )));
        }
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_project_check, m)?)
}
