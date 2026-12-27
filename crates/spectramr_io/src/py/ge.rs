//! Python shim of the GE P-file reader (`core/ge.rs`).

use super::core::ge::Pfile;
use super::read::{Record, read_new, read_out, selector};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)`: the frames of a P-file as complex64 `[line, channel, sample]`, slice by slice,
/// echo by echo. A header revision whose layout is not published is refused.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_ge<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Pfile>(py, &path, &self::selector(selector, None))
}

/// [`read_ge`] decoded straight into `out` (C-contiguous complex64 of the selection's shape).
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_ge_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, None);
    read_out::<Pfile>(py, &path, &sel, out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_ge, m)?)?;
    m.add_function(wrap_pyfunction!(read_ge_into, m)?)
}
