//! `plane_project_check`: the project shells' construction-time validation, so a bad knob raises
//! where and as the owner's constructor raises it (messages print the value as given), and an
//! unknown option name is refused.

use super::super::super::sample::args::{Args, Spec, unknown_option};
use super::super::super::transforms::stage_kinds::{Check, row, spec};
use super::super::plane::{err, refuse_unknown};
use super::stage_args::given_of;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
    match row(kind).and_then(|r| r.check.as_ref()) {
        Some(c) => check_options(c, options),
        None => Err(PyKeyError::new_err(format!(
            "no project stage checks options for {kind:?}"
        ))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_project_check, m)?)
}
