//! Python shims of the MetaImage and NRRD readers: each converts its arguments and hands the
//! core `Reader` to the shared mechanism in `read.rs`.

use super::core::metaimage::MetaImage;
use super::read::{Record, read_new, read_out, selector};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)` of a MetaImage (`.mha`, or `.mhd` with its data file), in file axis order.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_metaimage<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<MetaImage>(py, &path, &self::selector(selector, None))
}

/// [`read_metaimage`] decoded straight into `out`, which must already have the selection's shape
/// and dtype; returns the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_metaimage_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, None);
    read_out::<MetaImage>(py, &path, &sel, out, PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_metaimage, m)?)?;
    m.add_function(wrap_pyfunction!(read_metaimage_into, m)?)
}
