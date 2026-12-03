//! spectramr_native: Rust data-plane kernels. Torch stays the numeric core; this library owns the
//! host-side work (loader manipulations, writers) and hands results back as numpy/torch buffers.

mod abs_kernel;
mod dicom;
mod dicom_pixels;
mod dicom_plan;
mod dicom_py;
mod gzip_writer;
mod hdf5;
mod hdf5_attrs_py;
mod hdf5_data;
mod hdf5_filters;
mod hdf5_index;
mod hdf5_open;
mod hdf5_py;
#[cfg(test)]
mod hdf5_tests;
mod hdf5_types;
mod nifti;
mod nifti_affine;
mod nifti_data;
mod nifti_gzip;
mod nifti_kernels;
mod nifti_py;
mod nifti_x87;
mod philox;
mod png_writer;
mod poisson;
mod poisson_py;
mod py_alloc;
mod runtime;
mod scoped_par;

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
    let out = py_alloc::zeros::<f32>(py, x.shape(), false)?;
    {
        let mut w = out.readwrite();
        let dst = w
            .as_slice_mut()
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        py.detach(|| abs_kernel::magnitude_into(src, dst));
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
    py.detach(|| abs_kernel::magnitude_into(src, dst));
    Ok(())
}

#[pymodule]
fn spectramr_native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(magnitude, m)?)?;
    m.add_function(wrap_pyfunction!(magnitude_into, m)?)?;
    poisson_py::register(m)?;
    dicom_py::register(m)?;
    nifti_py::register(m)?;
    hdf5_py::register(m)?;
    gzip_writer::register(m)?;
    png_writer::register(m)?;
    runtime::register(m)
}
