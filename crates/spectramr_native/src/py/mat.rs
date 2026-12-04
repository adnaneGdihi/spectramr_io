//! Python shim of the MATLAB reader: `read_mat(path, key=None, selector=None) -> (array, attrs)`;
//! `key` names the variable, or `"var/field"` for a field of a 1x1 struct (see `core/mat.rs`).
//! `read_mat_into` decodes into a caller's writeable array and returns the attrs.

use super::core::mat::MatSource;
use super::read::{Record, read_new, read_out, selector};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)` of one variable of a MATLAB v5 or v7.3 file, in MATLAB's dims, F-ordered.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_mat<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<MatSource>(py, &path, &self::selector(selector, key))
}

/// [`read_mat`] decoded straight into `out` (the variable's shape, its dtype, F-ordered); returns
/// the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, key=None, selector=None))]
fn read_mat_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<MatSource>(py, &path, &sel, out, PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_mat, m)?)?;
    m.add_function(wrap_pyfunction!(read_mat_into, m)?)
}
