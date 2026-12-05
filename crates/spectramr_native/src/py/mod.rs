//! The PyO3 binding layer: argument conversion, GIL release, error mapping and numpy buffers
//! over `core`. Readers share one mechanism (`read.rs`); each Python function is a shim.

mod alloc;
mod arith;
mod bart;
mod classes;
mod fft;
mod ismrmrd;
mod kernels_args;
mod kernels_conv;
mod kernels_resample;
mod kernels_select;
mod mat;
mod math;
mod nifti;
mod plane;
mod poisson;
mod precision;
mod pt;
mod read;
mod read_cache;
mod readers;
mod rng;
mod runtime;
mod sample;
mod twix;
mod volumes;
mod writers;

use super::core;
use super::core::abs_kernel;
use numpy::ndarray::Dimension;
use numpy::{
    Complex32, Element, PyArrayDyn, PyArrayMethods, PyReadonlyArray, PyReadonlyArrayDyn,
    PyReadwriteArray, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn not_c_order(name: &str) -> PyErr {
    PyValueError::new_err(format!(
        "{name} must be C-contiguous (np.ascontiguousarray / tensor.contiguous())"
    ))
}

/// `a` as a row-major slice. `as_slice` alone also accepts Fortran order and returns it in
/// memory order, which every kernel here would read as row-major: a transposed array scrambled.
fn c_slice<'a, T: Element, D: Dimension>(
    name: &str,
    a: &'a PyReadonlyArray<'_, T, D>,
) -> PyResult<&'a [T]> {
    if !a.is_c_contiguous() {
        return Err(not_c_order(name));
    }
    a.as_slice().map_err(|_| not_c_order(name))
}

/// [`c_slice`] for a caller-owned output.
fn c_slice_mut<'a, T: Element, D: Dimension>(
    name: &str,
    a: &'a mut PyReadwriteArray<'_, T, D>,
) -> PyResult<&'a mut [T]> {
    if !a.is_c_contiguous() {
        return Err(not_c_order(name));
    }
    a.as_slice_mut().map_err(|_| not_c_order(name))
}

/// |x| for a complex64 array, returned as a new float32 array of the same shape.
#[pyfunction]
fn magnitude<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, Complex32>,
) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let src = c_slice("x", &x)?;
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
    let src = c_slice("x", &x)?;
    if x.shape() != out.shape() {
        return Err(PyValueError::new_err(format!(
            "shape mismatch: x {:?} vs out {:?}",
            x.shape(),
            out.shape()
        )));
    }
    let dst = c_slice_mut("out", &mut out)?;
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
    fft::register(m)?;
    kernels_select::register(m)?;
    kernels_conv::register(m)?;
    kernels_resample::register(m)?;
    rng::register(m)?;
    math::register(m)?;
    arith::register(m)?;
    sample::register(m)?;
    classes::register(m)?;
    precision::register(m)?;
    runtime::register(m)
}
