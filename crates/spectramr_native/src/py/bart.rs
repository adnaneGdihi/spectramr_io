//! Python shim of the BART reader: `read_cfl(path, selector=None) -> (array, attrs)`, a
//! complex64 array in BART's logical index order (see `core/cfl.rs`); `read_cfl_into` decodes
//! into a caller's writeable Fortran-ordered array and returns the attrs.

use super::core::cfl::Cfl;
use super::read::{Record, read_new, read_out, selector};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)` of the BART pair named by `path` (the `.cfl`, the `.hdr` or the basename).
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_cfl<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Cfl>(py, &path, &self::selector(selector, None))
}

/// [`read_cfl`] decoded straight into `out`, which must already have the selection's shape,
/// complex64 dtype and Fortran order; returns the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_cfl_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, None);
    read_out::<Cfl>(py, &path, &sel, out, PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_cfl, m)?)?;
    m.add_function(wrap_pyfunction!(read_cfl_into, m)?)
}
