//! `plane_project_check`: the project shells' construction-time validation, so a bad knob raises
//! where and as the owner's constructor raises it (messages print the value as given), and an
//! unknown option name is refused.

use super::super::super::sample::args::Args;
use super::super::super::transforms::stage_kinds::{Check, row};
use super::super::plane::err;
use super::stage_args::given_of;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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

/// The options the build of stage `name` reads, as `(name, required)` in the spec's order: what a
/// generic shell's `_plane_options()` hands over. A name no stage serves is a `KeyError`.
#[pyfunction]
fn plane_stage_spec(name: &str) -> PyResult<Vec<(&'static str, bool)>> {
    let r = row(name).ok_or_else(|| PyKeyError::new_err(name.to_owned()))?;
    Ok(r.build
        .spec
        .options
        .iter()
        .map(|o| (o.name, o.required))
        .collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_project_check, m)?)?;
    m.add_function(wrap_pyfunction!(plane_stage_spec, m)?)
}
