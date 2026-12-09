//! `plane_project_check`: the project shells' construction-time validation, so a bad knob raises
//! where and as the owner's constructor raises it (messages print the value as given), and an
//! unknown option name is refused.

use super::super::super::coils::compress::Solver;
use super::super::super::coils::dropout::{keep_error, keep_ok};
use super::super::super::sample::args::{Args, Spec, unknown_option};
use super::super::super::sample::pyrepr;
use super::super::super::transforms::project::slice_profile::Profile;
use super::super::super::transforms::stage_kinds::{Check, StageKind as K, checked, row, spec};
use super::super::plane::{err, refuse_unknown};
use super::stage_args::{given_of, int};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `EVAL_KEEP_REFERENCES` (`data.coils.eval_keep_reference`).
const EVAL_KEEP_REFERENCES: [&str; 2] = ["full", "subset"];

/// Refuses any option of `given` that `kind`'s row in `stage_kinds::STAGES` does not name.
pub(super) fn knobs(kind: &str, given: &Bound<'_, PyDict>) -> PyResult<()> {
    let allowed = spec(kind).map(Spec::names).unwrap_or_default();
    known_keys(kind, given, &allowed)
}

/// Refuses any key of `given` outside `allowed`, naming `kind`.
pub(super) fn known_keys(kind: &str, given: &Bound<'_, PyDict>, allowed: &[&str]) -> PyResult<()> {
    refuse_unknown(given, allowed, |k| {
        err(unknown_option(kind, k, allowed).into())
    })
}

pub(super) fn get<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?
        .ok_or_else(|| PyKeyError::new_err(k.to_owned()))
}

/// Runs a row's check over the options a shell gave.
fn check_options(c: &Check, options: &Bound<'_, PyDict>) -> PyResult<()> {
    let given = given_of(options)?;
    let args = Args::new(c.spec, &given).map_err(|r| err(r.into()))?;
    (c.run)(&args).map_err(|r| err(r.into()))
}

/// The owner constructor's checks of `kind`'s `options` (unknown options refused).
#[pyfunction]
fn plane_project_check(kind: &str, options: &Bound<'_, PyDict>) -> PyResult<()> {
    if let Some(c) = row(kind).and_then(|r| r.check.as_ref()) {
        return check_options(c, options);
    }
    let builtins = options.py().import("builtins")?;
    match checked(kind) {
        Some(K::CoilSubset) => {
            knobs(kind, options)?;
            let keep = get(options, "keep")?;
            let indices: Vec<i64> = keep
                .try_iter()?
                .map(|i| int(&i?))
                .collect::<PyResult<_>>()?;
            if !keep_ok(&indices) {
                let shown = builtins.getattr("list")?.call1((&keep,))?;
                return Err(err(keep_error(&shown.str()?.to_string())));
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
        Some(K::SliceProfileTransform) => {
            knobs(kind, options)?;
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
        Some(sk @ (K::HomomorphicBiasFieldDecomposition | K::HomomorphicBiasFieldCorrection)) => {
            if sk == K::HomomorphicBiasFieldCorrection {
                let f = get(options, "foreground_fraction")?;
                if !(f.gt(0)? && f.lt(1)?) {
                    return Err(PyValueError::new_err(format!(
                        "foreground_fraction must lie in (0, 1), got {}",
                        f.str()?
                    )));
                }
            }
            knobs(kind, options)?;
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
        Some(K::CoilWhitening) => {
            knobs(kind, options)?;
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
        Some(K::CoilCombineTransform) => {
            knobs(kind, options)?;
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
        Some(K::ScoutAcquisitionTransform) => {
            knobs(kind, options)?;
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
        Some(K::SVDCoilCompressionOnInput) => {
            knobs(kind, options)?;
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
        _ => return super::stage_args_project_b::check(kind, options),
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_project_check, m)?)
}
