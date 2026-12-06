//! `plane_project_check`: the project shells' construction-time validation, so a bad knob raises
//! where and as the owner's constructor raises it (messages print the value as given), and an
//! unknown option name is refused.

use super::super::super::coils::compress::Solver;
use super::super::super::sample::pyrepr;
use super::super::super::transforms::project::slice_profile::Profile;
use super::stage_args::int;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `EVAL_KEEP_REFERENCES` (`data.coils.eval_keep_reference`).
const EVAL_KEEP_REFERENCES: [&str; 2] = ["full", "subset"];

pub(super) fn knobs<'py>(kind: &str, given: &Bound<'py, PyDict>, allowed: &[&str]) -> PyResult<()> {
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

pub(super) fn get<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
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
        "PhaseResidualTransform" => {
            knobs(kind, options, &["kernel_size", "keys", "output_key"])?;
            let k = get(options, "kernel_size")?;
            if k.lt(1)? || k.rem(2)?.eq(0)? {
                return Err(PyValueError::new_err(format!(
                    "kernel_size must be a positive odd integer; got {}",
                    k.str()?
                )));
            }
        }
        "ResolutionDegradation" => {
            knobs(kind, options, &["fractions"])?;
            let fr = get(options, "fractions")?;
            let float = builtins.getattr("float")?;
            let mut bad = !fr.is_truthy()?;
            for f in fr.try_iter()? {
                let v: f64 = float.call1((f?,))?.extract()?;
                bad |= !(v > 0.0 && v <= 1.0);
            }
            if bad {
                return Err(PyValueError::new_err(format!(
                    "fractions must be a non-empty list in (0, 1], got {}.",
                    builtins.getattr("list")?.call1((fr,))?.repr()?
                )));
            }
        }
        "SliceProfileTransform" => {
            knobs(
                kind,
                options,
                &["profile", "slice_thickness_mm", "kernel_length"],
            )?;
            let (p, t, k) = (
                get(options, "profile")?,
                get(options, "slice_thickness_mm")?,
                get(options, "kernel_length")?,
            );
            let known = Profile::NAMES;
            if !p
                .extract::<String>()
                .is_ok_and(|p| known.contains(&p.as_str()))
            {
                return Err(PyValueError::new_err(format!(
                    "profile must be one of {}, got {}",
                    pyrepr::list(&known),
                    p.repr()?
                )));
            }
            if t.le(0)? {
                return Err(PyValueError::new_err(format!(
                    "slice_thickness_mm must be > 0, got {}",
                    t.str()?
                )));
            }
            if k.lt(3)? {
                return Err(PyValueError::new_err(format!(
                    "kernel_length must be >= 3, got {}",
                    k.str()?
                )));
            }
            if !p.eq("shinnar_le_roux")? && k.rem(2)?.eq(0)? {
                let k = int(&k)?;
                return Err(PyValueError::new_err(format!(
                    "kernel_length must be odd, got {k}; use {} or {}",
                    k - 1,
                    k + 1
                )));
            }
        }
        "HomomorphicBiasFieldDecomposition" | "HomomorphicBiasFieldCorrection" => {
            let mut allowed = vec!["smoothness", "kernel_size"];
            if kind == "HomomorphicBiasFieldCorrection" {
                allowed.push("foreground_fraction");
                let f = get(options, "foreground_fraction")?;
                if !(f.gt(0)? && f.lt(1)?) {
                    return Err(PyValueError::new_err(format!(
                        "foreground_fraction must lie in (0, 1), got {}",
                        f.str()?
                    )));
                }
            }
            knobs(kind, options, &allowed)?;
            let (sm, k) = (get(options, "smoothness")?, get(options, "kernel_size")?);
            if sm.le(0)? {
                return Err(PyValueError::new_err(format!(
                    "smoothness must be positive, got {}",
                    sm.str()?
                )));
            }
            if k.rem(2)?.eq(0)? {
                return Err(PyValueError::new_err(format!(
                    "kernel_size must be odd, got {}",
                    k.str()?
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
        "NoiseGateTransform" => {
            knobs(
                kind,
                options,
                &["keys", "threshold_percentile", "mask_value"],
            )?;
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
            knobs(
                kind,
                options,
                &[
                    "acceleration",
                    "center_fraction",
                    "mask_type",
                    "image_key",
                    "target_key",
                ],
            )?;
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
            if !s.is_some_and(|s| Solver::NAMES.contains(&s.as_str())) {
                return Err(PyValueError::new_err(format!(
                    "basis_solver must be one of {}, got {}.",
                    Solver::names(),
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
        other => return super::stage_args_project_b::check(other, options),
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_project_check, m)?)
}
