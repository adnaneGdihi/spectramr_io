//! Python shims of the MetaImage and NRRD readers: each converts its arguments and hands the
//! core `Reader` to the shared mechanism in `read.rs`.

use super::core::gipl::Gipl;
use super::core::metaimage::MetaImage;
use super::core::nrrd::Nrrd;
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

/// `(array, attrs)` of an NRRD (inline or detached data file), in file axis order.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_nrrd<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Nrrd>(py, &path, &self::selector(selector, None))
}

/// [`read_nrrd`] decoded straight into `out` (exact shape and dtype); returns the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_nrrd_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, None);
    read_out::<Nrrd>(py, &path, &sel, out, PyValueError::new_err)
}

/// `(array, attrs)` of a GIPL (`.gipl`, `.gipl.gz`), in file axis order.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_gipl<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Gipl>(py, &path, &self::selector(selector, None))
}

/// [`read_gipl`] decoded straight into `out` (exact shape and dtype); returns the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_gipl_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, None);
    read_out::<Gipl>(py, &path, &sel, out, PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_gipl, m)?)?;
    m.add_function(wrap_pyfunction!(read_gipl_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_nrrd, m)?)?;
    m.add_function(wrap_pyfunction!(read_nrrd_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_metaimage, m)?)?;
    m.add_function(wrap_pyfunction!(read_metaimage_into, m)?)
}
