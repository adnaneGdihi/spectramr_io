//! Python shim of `core/gifti.rs` and `core/cifti.rs`: the surface and grayordinate readers a
//! cortical-surface dataset calls, each returning one float32 array. CPU-only host I/O.

use super::core::{cifti, gifti};
use super::read::to_py;
use numpy::ndarray::IxDyn;
use numpy::npyffi::NPY_ORDER;
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;
use std::path::PathBuf;

/// `data` (in the file's memory order) as an array of `shape`, a reshaped view of the decoded
/// vector: no second copy of the result is made.
fn array<'py>(
    py: Python<'py>,
    shape: &[usize],
    fortran: bool,
    data: Vec<f32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let order = if fortran {
        NPY_ORDER::NPY_FORTRANORDER
    } else {
        NPY_ORDER::NPY_CORDER
    };
    PyArray1::from_vec(py, data).reshape_with_order(IxDyn(shape), order)
}

/// The first `DataArray` of a GIFTI file (`.gii`) as float32, in the file's dimensions.
#[pyfunction]
fn read_gifti(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArrayDyn<f32>>> {
    let s = py
        .detach(|| gifti::read_gifti(&path))
        .map_err(|e| to_py("gifti", e))?;
    array(py, &s.shape, s.fortran, s.data)
}

/// The data matrix of a CIFTI-2 file (`.dscalar.nii`, `.dtseries.nii`, ...), `.nii` or
/// `.nii.gz`, as float32 with nibabel's shape (`dim[5..]`).
#[pyfunction]
fn read_cifti(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArrayDyn<f32>>> {
    let c = py
        .detach(|| cifti::read_cifti(&path))
        .map_err(|e| to_py("cifti", e))?;
    array(py, &c.shape, true, c.data)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_gifti, m)?)?;
    m.add_function(wrap_pyfunction!(read_cifti, m)?)
}
