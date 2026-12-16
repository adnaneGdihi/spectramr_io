//! Python bindings of `kernels/conv` (scipy.ndimage semantics): C-contiguous float32/float64
//! arrays borrowed in, the caller's array out, GIL released, an overlapping output refused.

use super::super::kernels::conv;
#[cfg(feature = "parity")]
use super::super::kernels::math::Real;
use super::plane::err;
#[cfg(feature = "parity")]
use super::plane::{dispatch, dtype_name, no_overlap, shape_of, threads_of};
#[cfg(feature = "parity")]
use numpy::{Element, PyReadonlyArrayDyn, PyReadwriteArrayDyn, PyUntypedArrayMethods};
#[cfg(feature = "parity")]
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// What one call does to the borrowed slices.
#[cfg(feature = "parity")]
enum Op<'a> {
    Gaussian { sigmas: &'a [f64], truncate: f64 },
    Correlate { weights: &'a [f64], axis: usize },
}

#[cfg(feature = "parity")]
fn run_t<T: Real + Element>(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    op: Op<'_>,
    mode: conv::ExtendMode,
    threads: usize,
) -> PyResult<()> {
    let a: PyReadonlyArrayDyn<'_, T> = x.extract()?;
    let mut o: PyReadwriteArrayDyn<'_, T> = out.extract()?;
    let shape = a.shape().to_vec();
    let s = super::c_slice("x", &a)?;
    let d = super::c_slice_mut("out", &mut o)?;
    py.detach(|| match op {
        Op::Gaussian { sigmas, truncate } => {
            conv::gaussian_filter_threads(s, d, &shape, sigmas, truncate, mode, threads)
        }
        Op::Correlate { weights, axis } => {
            conv::correlate1d_threads(Some(s), d, &shape, axis, weights, mode, threads)
        }
    })
    .map_err(err)
}

#[cfg(feature = "parity")]
fn dispatch_op(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    op: Op<'_>,
    mode: &str,
    cval: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let d = dtype_name("x", x)?;
    if dtype_name("out", out)? != d {
        return Err(PyTypeError::new_err("out must have the dtype of x"));
    }
    if shape_of(x)? != shape_of(out)? {
        return Err(PyValueError::new_err("out must have the shape of x"));
    }
    no_overlap(py, x, out)?;
    let mode = conv::mode_of(mode, cval).map_err(err)?;
    let t = threads_of(threads)?;
    dispatch!(d, "the Gaussian filter", |T| run_t::<T>(py, x, out, op, mode, t), [
        f32 => "float32", f64 => "float64",
    ])
}

/// `scipy.ndimage.gaussian_filter(x, sigmas, mode=mode, cval=cval, truncate=truncate)` into
/// `out`; `sigmas` in voxels, one per axis (data/volumes/noise.py divides the mm std by the spacing).
#[pyfunction]
#[pyo3(signature = (x, out, sigmas, truncate=4.0, mode="reflect", cval=0.0, threads=None))]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "parity")]
fn gaussian_filter_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    sigmas: Vec<f64>,
    truncate: f64,
    mode: &str,
    cval: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let op = Op::Gaussian {
        sigmas: &sigmas,
        truncate,
    };
    dispatch_op(py, x, out, op, mode, cval, threads)
}

/// `scipy.ndimage.correlate1d(x, weights, axis, mode=mode, cval=cval, origin=0)` into `out`.
#[pyfunction]
#[pyo3(signature = (x, out, weights, axis, mode="reflect", cval=0.0, threads=None))]
#[allow(clippy::too_many_arguments)]
#[cfg(feature = "parity")]
fn correlate1d_into(
    py: Python<'_>,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    weights: Vec<f64>,
    axis: isize,
    mode: &str,
    cval: f64,
    threads: Option<usize>,
) -> PyResult<()> {
    let nd = shape_of(x)?.len() as isize;
    let a = if axis < 0 { axis + nd } else { axis };
    if a < 0 || a >= nd {
        return Err(PyValueError::new_err(format!(
            "axis {axis} out of range for {nd} dims"
        )));
    }
    let op = Op::Correlate {
        weights: &weights,
        axis: a as usize,
    };
    dispatch_op(py, x, out, op, mode, cval, threads)
}

/// scipy's Gaussian weights `_gaussian_kernel1d(sigma, 0, int(truncate * sigma + 0.5))` (libm `exp`).
#[pyfunction]
#[pyo3(signature = (sigma, truncate=4.0))]
fn gaussian_weights(sigma: f64, truncate: f64) -> PyResult<Vec<f64>> {
    conv::gaussian_weights_scipy(sigma, truncate).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(gaussian_filter_into, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(correlate1d_into, m)?)?;
    m.add_function(wrap_pyfunction!(gaussian_weights, m)?)
}
