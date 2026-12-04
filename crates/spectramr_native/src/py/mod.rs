//! The PyO3 binding layer: argument conversion, GIL release, error mapping and numpy buffers
//! over `core`. Readers share one mechanism (`read.rs`); each Python function is a shim.

mod alloc;
mod bart;
mod ismrmrd;
mod mat;
mod nifti;
mod poisson;
mod pt;
mod read;
mod read_cache;
mod readers;
mod runtime;
mod twix;
mod volumes;
mod writers;

use super::core;
use super::core::abs_kernel;
use numpy::{
    Complex32, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyReadwriteArrayDyn,
    PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn contiguous<'a, T: numpy::Element>(a: &'a PyReadonlyArrayDyn<'_, T>) -> PyResult<&'a [T]> {
    a.as_slice()
        .map_err(|_| PyValueError::new_err("array must be C-contiguous (call .contiguous())"))
}

/// |x| for a complex64 array, returned as a new float32 array of the same shape.
#[pyfunction]
fn magnitude<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, Complex32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let src = contiguous(&x)?;
    let out = alloc::zeros::<f32>(py, x.shape(), false)?;
    {
        let mut w = out.readwrite();
        let dst = w
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| abs_kernel::magnitude_into(src, dst))
            .map_err(PyValueError::new_err)?;
    }
    Ok(out)
}

/// |x| written into a caller-owned float32 buffer (e.g. a torch pinned tensor's `.numpy()`).
#[pyfunction]
fn magnitude_into(
    py: Python<'_>,
    x: PyReadonlyArrayDyn<'_, Complex32>,
    mut out: PyReadwriteArrayDyn<'_, f32>,
) -> PyResult<()> {
    let src = contiguous(&x)?;
    if x.shape() != out.shape() {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: x {:?} vs out {:?}",
            x.shape(),
            out.shape()
        )));
    }
    let dst = out
        .as_slice_mut()
        .map_err(|_| PyValueError::new_err("out must be C-contiguous"))?;
    py.detach(|| abs_kernel::magnitude_into(src, dst))
        .map_err(PyValueError::new_err)?;
    Ok(())
}

#[pymodule]
fn spectramr_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(magnitude, m)?)?;
    m.add_function(wrap_pyfunction!(magnitude_into, m)?)?;
    poisson::register(m)?;
    nifti::register(m)?;
    readers::register(m)?;
    twix::register(m)?;
    pt::register(m)?;
    bart::register(m)?;
    mat::register(m)?;
    read_cache::register(m)?;
    ismrmrd::register(m)?;
    writers::register(m)?;
    volumes::register(m)?;
    runtime::register(m)
}
