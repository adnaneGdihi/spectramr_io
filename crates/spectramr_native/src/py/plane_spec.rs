//! Python surface of `plan/`: `plane_table()` as `{area: {kind: {status, options, reason}}}`,
//! and the spec check, whose refusal raises `spectramr.data.plane_spec.errors.PlaneRefused`.

use super::super::plan::Refusal;
use super::super::plan::spec;
use super::super::plan::table;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The largest spec accepted. Real specs are about 32 KB; the parsed tree costs up to ~32 bytes
/// per 2 input bytes, so this bounds a parse at ~64 MB instead of letting a huge input abort.
pub const MAX_SPEC_BYTES: usize = 4 << 20;

fn sized(data: &[u8]) -> PyResult<&[u8]> {
    if data.len() > MAX_SPEC_BYTES {
        return Err(PyValueError::new_err(format!(
            "a plane spec of {} bytes exceeds the {MAX_SPEC_BYTES}-byte limit",
            data.len()
        )));
    }
    Ok(data)
}

fn refused(py: Python<'_>, r: Refusal) -> PyErr {
    let raised = py
        .import("spectramr.data.plane_spec.errors")
        .and_then(|m| m.getattr("PlaneRefused"))
        .and_then(|cls| cls.call1((r.area, r.kind, r.option, r.reason)));
    match raised {
        Ok(exc) => PyErr::from_value(exc),
        Err(e) => e,
    }
}

/// Every row of the plane's declaration listing.
#[pyfunction]
fn plane_table(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let out = PyDict::new(py);
    for r in table::plane_table() {
        let area = match out.get_item(r.area)? {
            Some(a) => a.cast_into::<PyDict>()?,
            None => {
                let a = PyDict::new(py);
                out.set_item(r.area, &a)?;
                a
            }
        };
        let row = PyDict::new(py);
        row.set_item("status", r.status.label())?;
        row.set_item("options", r.options)?;
        row.set_item("reason", r.reason)?;
        area.set_item(r.kind, row)?;
    }
    Ok(out)
}

/// The digest of canonical `PlaneSpec` bytes once every kind, option and rule is served.
#[pyfunction]
fn plane_spec_check(py: Python<'_>, data: &[u8]) -> PyResult<String> {
    let data = sized(data)?;
    py.detach(|| spec::plane_spec_check(data))
        .map_err(|r| refused(py, r))
}

/// The digest of canonical `PlaneSpec` bytes after the form, version and shape checks only.
#[pyfunction]
fn plane_spec_digest(py: Python<'_>, data: &[u8]) -> PyResult<String> {
    let data = sized(data)?;
    py.detach(|| spec::parse(data).map(|c| c.digest))
        .map_err(|r| refused(py, r))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_table, m)?)?;
    m.add_function(wrap_pyfunction!(plane_spec_check, m)?)?;
    m.add_function(wrap_pyfunction!(plane_spec_digest, m)?)
}
