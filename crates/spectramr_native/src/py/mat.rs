//! Python shim of the MATLAB reader: `read_mat(path, key=None, selector=None) -> (array, attrs)`;
//! `key` names the variable, or `"var/field"` for a field of a 1x1 struct (see `core/mat.rs`).

use super::core::mat::MatSource;
use super::read::{Record, read_new, selector};
use pyo3::prelude::*;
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_mat, m)?)
}
