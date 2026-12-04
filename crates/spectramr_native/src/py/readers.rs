//! Python shims of the readers other than NIfTI: each converts its arguments and hands the
//! core `Reader` to the shared mechanism in `read.rs`.

use super::core::dicom_plan::Plan as Dicom;
use super::core::hdf5;
use super::core::hdf5_source::Hdf5Source;
use super::core::npy::Npy;
use super::core::png_read::Png;
use super::read::{Record, read_new, read_out, selector};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)` for a DICOM file or a series directory ordered along the slice normal.
///
/// The stored samples, rescaled to float64 when any slice carries both RescaleSlope and
/// RescaleIntercept (per frame for Enhanced MR), indexed by `selector` (ints, slices; Ellipsis
/// on a file). `attrs["affine"]` is LPS (`attrs["frame"]`); see `core/dicom_geometry.rs`.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_dicom<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Dicom>(py, &path, &self::selector(selector, None))
}

/// [`read_dicom`] decoded straight into `out`, which must already have the selection's shape
/// and dtype; returns the attrs.
#[pyfunction]
#[pyo3(signature = (path, out, selector=None))]
fn read_dicom_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, None);
    read_out::<Dicom>(py, &path, &sel, out, PyValueError::new_err)
}

/// `(array, record)`: the selection of `dataset` (the file's only dataset when `None`).
#[pyfunction]
#[pyo3(signature = (path, dataset=None, selector=None))]
fn read_hdf5<'py>(
    py: Python<'py>,
    path: PathBuf,
    dataset: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Hdf5Source>(py, &path, &self::selector(selector, dataset))
}

/// Reads the selection into `out` (C-contiguous, writeable, exact shape and dtype); returns the record.
#[pyfunction]
#[pyo3(signature = (path, dataset, out, selector=None))]
fn read_hdf5_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    dataset: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, dataset);
    read_out::<Hdf5Source>(py, &path, &sel, out, PyValueError::new_err)
}

/// Closes every cached handle of this process.
#[pyfunction]
fn hdf5_close_all() {
    hdf5::close_all();
}

/// Number of HDF5 files this process holds open.
#[pyfunction]
fn hdf5_open_files() -> usize {
    hdf5::open_count()
}

/// `(array, attrs)` of a `.npy`, or of array `key` of a `.npz` (its only array when `None`);
/// native-endian, in the file's C or Fortran order. Object arrays and exotic dtypes raise.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_npy<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Npy>(py, &path, &self::selector(selector, key))
}

/// [`read_npy`] straight into `out` (exact shape and dtype, the file's memory order).
#[pyfunction]
#[pyo3(signature = (path, key, out, selector=None))]
fn read_npy_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<Npy>(py, &path, &sel, out, PyValueError::new_err)
}

/// `(array, attrs)` of a PNG: `(H, W)` or `(H, W, C)` uint8/uint16, palettes expanded.
#[pyfunction]
#[pyo3(signature = (path, selector=None))]
fn read_png<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Png>(py, &path, &self::selector(selector, None))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_dicom, m)?)?;
    m.add_function(wrap_pyfunction!(read_dicom_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_hdf5, m)?)?;
    m.add_function(wrap_pyfunction!(read_hdf5_into, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_close_all, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_open_files, m)?)?;
    m.add_function(wrap_pyfunction!(read_npy, m)?)?;
    m.add_function(wrap_pyfunction!(read_npy_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_png, m)?)?;
    m.add("HDF5_MAX_OPEN_FILES", hdf5::max_open())
}
