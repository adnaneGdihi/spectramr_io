//! Python shims of the TWIX reader: the measurement is named by `key` (an index; the last one
//! when `None`), the selection indexes the imaging lines.

use super::core::twix::Twix;
use super::read::{Record, read_new, read_out, selector};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)`: the imaging lines of a `.dat` as complex64 `[line, channel, sample]`.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_twix<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Twix>(py, &path, &self::selector(selector, key))
}

/// [`read_twix`] decoded straight into `out` (C-contiguous complex64 of the selection's shape).
#[pyfunction]
#[pyo3(signature = (path, out, key=None, selector=None))]
fn read_twix_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<Twix>(py, &path, &sel, out, PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_twix, m)?)?;
    m.add_function(wrap_pyfunction!(read_twix_into, m)?)
}
