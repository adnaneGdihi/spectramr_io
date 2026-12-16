//! Python shim of `core/gifti.rs` and `core/cifti.rs`: the surface and grayordinate readers a
//! cortical-surface dataset calls, each returning one float32 array. CPU-only host I/O.

use super::alloc::empty;
use super::core::{cifti, gifti};
use super::read::to_py;
use numpy::{PyArrayDyn, PyArrayMethods};
use pyo3::prelude::*;
use std::path::PathBuf;

fn array<'py>(
    py: Python<'py>,
    shape: &[usize],
    fortran: bool,
    data: &[f32],
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let a = empty::<f32>(py, shape, fortran)?;
    // SAFETY: a fresh array no other reference sees; the copy writes every element.
    unsafe { a.as_slice_mut()? }.copy_from_slice(data);
    Ok(a)
}

/// The first `DataArray` of a GIFTI file (`.gii`) as float32, in the file's dimensions.
#[pyfunction]
fn read_gifti(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArrayDyn<f32>>> {
    let s = py
        .detach(|| gifti::read_gifti(&path))
        .map_err(|e| to_py("gifti", e))?;
    array(py, &s.shape, s.fortran, &s.data)
}

/// The data matrix of a CIFTI-2 file (`.dscalar.nii`, `.dtseries.nii`, ...), `.nii` or
/// `.nii.gz`, as float32 with nibabel's shape (`dim[5..]`).
#[pyfunction]
fn read_cifti(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyArrayDyn<f32>>> {
    let c = py
        .detach(|| cifti::read_cifti(&path))
        .map_err(|e| to_py("cifti", e))?;
    array(py, &c.shape, true, &c.data)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_gifti, m)?)?;
    m.add_function(wrap_pyfunction!(read_cifti, m)?)
}
