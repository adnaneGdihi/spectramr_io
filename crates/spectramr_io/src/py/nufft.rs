//! Python bindings of `kernels/nufft`: a float32 `(2, M)` trajectory (radians per voxel, row 0 on
//! image axis 0), complex64 C-contiguous buffers, the caller's output (`*_into`), the GIL released
//! around the plan and the transform. `threads` defaults to the library's count.

use super::super::kernels::nufft::{self, Geometry, Plan};
use super::plane::{err, no_overlap, threads_of};
use super::{c_slice, c_slice_mut};
use num_complex::Complex;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyReadwriteArray1, PyReadwriteArray2, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type C32 = Complex<f32>;

/// The plan of `traj` on an `(height, width)` image with the owners' parameters.
fn plan_of(
    py: Python<'_>,
    traj: &PyReadonlyArray2<'_, f32>,
    h: usize,
    w: usize,
    t: usize,
) -> PyResult<Plan> {
    if traj.shape()[0] != 2 {
        return Err(PyValueError::new_err(format!(
            "traj must be (2, M), got {:?}",
            traj.shape()
        )));
    }
    let m = traj.shape()[1];
    let k = c_slice("traj", traj)?;
    py.detach(|| Plan::new(Geometry::owner_default(h, w)?, &k[..m], &k[m..], t))
        .map_err(err)
}

/// `images` `(..., H, W)` to `out` `(..., M)`: `y_j = sum_n x_n exp(-i k_j . (n - N / 2))`.
#[pyfunction]
#[pyo3(signature = (traj, images, out, threads=None))]
fn nufft2d_forward_into(
    py: Python<'_>,
    traj: PyReadonlyArray2<'_, f32>,
    images: PyReadonlyArrayDyn<'_, C32>,
    mut out: PyReadwriteArrayDyn<'_, C32>,
    threads: Option<usize>,
) -> PyResult<()> {
    let sh = images.shape();
    if sh.len() < 2 {
        return Err(PyValueError::new_err("images must be (..., H, W)"));
    }
    no_overlap(py, images.as_any(), out.as_any())?;
    let (h, w) = (sh[sh.len() - 2], sh[sh.len() - 1]);
    let t = threads_of(threads)?;
    let plan = plan_of(py, &traj, h, w, t)?;
    let x = c_slice("images", &images)?;
    let y = c_slice_mut("out", &mut out)?;
    py.detach(|| nufft::forward_into(&plan, x, y, t))
        .map_err(err)
}

/// `samples` `(..., M)` (times `weights` `(M,)` when given) to `out` `(..., H, W)` by the adjoint.
#[pyfunction]
#[pyo3(signature = (traj, samples, out, weights=None, threads=None))]
fn nufft2d_adjoint_into(
    py: Python<'_>,
    traj: PyReadonlyArray2<'_, f32>,
    samples: PyReadonlyArrayDyn<'_, C32>,
    mut out: PyReadwriteArrayDyn<'_, C32>,
    weights: Option<PyReadonlyArray1<'_, f32>>,
    threads: Option<usize>,
) -> PyResult<()> {
    let sh = out.shape().to_vec();
    if sh.len() < 2 {
        return Err(PyValueError::new_err("out must be (..., H, W)"));
    }
    no_overlap(py, samples.as_any(), out.as_any())?;
    let t = threads_of(threads)?;
    let plan = plan_of(py, &traj, sh[sh.len() - 2], sh[sh.len() - 1], t)?;
    let y = c_slice("samples", &samples)?;
    let wt = weights
        .as_ref()
        .map(|w| c_slice("weights", w))
        .transpose()?;
    let x = c_slice_mut("out", &mut out)?;
    py.detach(|| nufft::adjoint_into(&plan, y, wt, x, t))
        .map_err(err)
}

/// Pipe-Menon density compensation of `traj` on an `(height, width)` image into `out` `(M,)`
/// (serial: it runs once per trajectory).
#[pyfunction]
fn nufft2d_dcf_into(
    py: Python<'_>,
    traj: PyReadonlyArray2<'_, f32>,
    height: usize,
    width: usize,
    iterations: usize,
    mut out: PyReadwriteArray1<'_, f32>,
) -> PyResult<()> {
    let t = threads_of(None)?;
    let plan = plan_of(py, &traj, height, width, t)?;
    let d = c_slice_mut("out", &mut out)?;
    let k = c_slice("traj", &traj)?;
    let m = k.len() / 2;
    py.detach(|| nufft::pipe_dcf_into(&plan, &k[..m], &k[m..], iterations, d))
        .map_err(err)
}

/// [`nufft2d_dcf_into`] into a new array.
#[pyfunction]
fn nufft2d_dcf<'py>(
    py: Python<'py>,
    traj: PyReadonlyArray2<'py, f32>,
    height: usize,
    width: usize,
    iterations: usize,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    let out = PyArray1::<f32>::zeros(py, traj.shape()[1], false);
    nufft2d_dcf_into(py, traj, height, width, iterations, out.readwrite())?;
    Ok(out)
}

/// Pipe-Menon density compensation of each prefix `traj[:, :lengths[t]]`, solved on that prefix
/// alone, into `out` `(T, M)` (zero past `lengths[t]`); `normalise` divides each row by its mean
/// (`pipe_menon_prefix_dcf`'s `weights / weights.mean()`). The solver is the NUFFT grid's, not the
/// dense `IterativeDCF` kernel (owner ruling 2026-12-09), so the weights agree in shape, not bits.
#[pyfunction]
#[pyo3(signature = (traj, lengths, height, width, iterations, out, normalise=true, threads=None))]
#[allow(clippy::too_many_arguments)]
fn nufft2d_prefix_dcf_into(
    py: Python<'_>,
    traj: PyReadonlyArray2<'_, f32>,
    lengths: Vec<usize>,
    height: usize,
    width: usize,
    iterations: usize,
    mut out: PyReadwriteArray2<'_, f32>,
    normalise: bool,
    threads: Option<usize>,
) -> PyResult<()> {
    let t = threads_of(threads)?;
    if out.shape() != [lengths.len(), traj.shape()[1]] {
        return Err(PyValueError::new_err(format!(
            "out must be ({}, {}), got {:?}",
            lengths.len(),
            traj.shape()[1],
            out.shape()
        )));
    }
    let plan = plan_of(py, &traj, height, width, t)?;
    let d = c_slice_mut("out", &mut out)?;
    let k = c_slice("traj", &traj)?;
    let m = k.len() / 2;
    let p = nufft::Prefixes {
        lens: &lengths,
        iterations,
        normalise,
        threads: t,
    };
    py.detach(|| nufft::pipe_dcf_prefixes_into(&plan, &k[..m], &k[m..], &p, d))
        .map_err(err)
}

/// [`nufft2d_prefix_dcf_into`] into a new `(T, M)` array.
#[pyfunction]
#[pyo3(signature = (traj, lengths, height, width, iterations, normalise=true, threads=None))]
#[allow(clippy::too_many_arguments)]
fn nufft2d_prefix_dcf<'py>(
    py: Python<'py>,
    traj: PyReadonlyArray2<'py, f32>,
    lengths: Vec<usize>,
    height: usize,
    width: usize,
    iterations: usize,
    normalise: bool,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let out = PyArray2::<f32>::zeros(py, [lengths.len(), traj.shape()[1]], false);
    nufft2d_prefix_dcf_into(
        py,
        traj,
        lengths,
        height,
        width,
        iterations,
        out.readwrite(),
        normalise,
        threads,
    )?;
    Ok(out)
}

#[cfg(feature = "cuda")]
#[path = "nufft_cuda.rs"]
mod cuda;
#[path = "nufft_toeplitz.rs"]
mod toeplitz;

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    cuda::register(m)?;
    toeplitz::register(m)?;
    m.add_function(wrap_pyfunction!(nufft2d_forward_into, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_adjoint_into, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_dcf_into, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_prefix_dcf_into, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_prefix_dcf, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_dcf, m)?)
}
