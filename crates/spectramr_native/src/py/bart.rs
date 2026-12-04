//! Python shim of the BART reader: `read_cfl(path, selector=None) -> (array, attrs)`, a
//! complex64 array in BART's logical index order (see `core/cfl.rs`).

use super::core::cfl::Cfl;
use super::read::{Record, read_new, selector};
use pyo3::prelude::*;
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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_cfl, m)?)
}
