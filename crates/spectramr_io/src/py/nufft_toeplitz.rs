//! Python bindings of the Toeplitz normal operator `A^H W A` (`kernels::nufft::toeplitz`, the
//! owners' `torchkbnufft.calc_toeplitz_kernel` and `ToepNufft`, `norm=None`): the kernel DFT of a
//! float32 `(2, M)` trajectory as a `(2H, 2W)` complex64 array (`1 / (4 H W)` folded in, where
//! `torchkbnufft`'s kernel leaves it to `ifftn`), and its application to complex64 `(..., H, W)`
//! images. The GIL is released around the build and the apply. The CUDA bindings take
//! `data_ptr()` integers on torch's ordinal and stream (`spectramr_io.toeplitz_entries`).

use super::super::plane::{err, no_overlap, threads_of};
use super::super::{c_slice, c_slice_mut};
use crate::kernels::nufft::{Geometry, Toeplitz, apply_khat_into};
use num_complex::Complex;
use numpy::{
    PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArrayDyn,
    PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

type C32 = Complex<f32>;

/// The kernel DFT `(2 height, 2 width)` of `traj` `(2, M)` with `weights` `(M,)` (1 when absent).
#[pyfunction]
#[pyo3(signature = (traj, height, width, weights=None, threads=None))]
fn nufft2d_toeplitz_kernel<'py>(
    py: Python<'py>,
    traj: PyReadonlyArray2<'py, f32>,
    height: usize,
    width: usize,
    weights: Option<PyReadonlyArray1<'py, f32>>,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyArray2<C32>>> {
    if traj.shape()[0] != 2 {
        return Err(PyValueError::new_err(format!(
            "traj must be (2, M), got {:?}",
            traj.shape()
        )));
    }
    let m = traj.shape()[1];
    let t = threads_of(threads)?;
    let k = c_slice("traj", &traj)?;
    let wt = weights
        .as_ref()
        .map(|w| c_slice("weights", w))
        .transpose()?;
    let op = py
        .detach(|| {
            let geo = Geometry::owner_default(height, width)?;
            Toeplitz::new(geo, &k[..m], &k[m..], wt, t)
        })
        .map_err(err)?;
    Ok(PyArray1::from_vec(py, op.into_khat()).reshape([2 * height, 2 * width])?)
}

/// `A^H W A` of every `(H, W)` item of `images` `(..., H, W)` into `out` (same shape) with the
/// kernel DFT `khat` `(2H, 2W)` of [`nufft2d_toeplitz_kernel`].
#[pyfunction]
#[pyo3(signature = (khat, images, out, threads=None))]
fn nufft2d_toeplitz_apply_into(
    py: Python<'_>,
    khat: PyReadonlyArray2<'_, C32>,
    images: PyReadonlyArrayDyn<'_, C32>,
    mut out: PyReadwriteArrayDyn<'_, C32>,
    threads: Option<usize>,
) -> PyResult<()> {
    let sh = images.shape().to_vec();
    if sh.len() < 2 || out.shape() != sh.as_slice() {
        return Err(PyValueError::new_err(format!(
            "images must be (..., H, W) and out the same shape, got {sh:?} and {:?}",
            out.shape()
        )));
    }
    let (h, w) = (sh[sh.len() - 2], sh[sh.len() - 1]);
    if khat.shape() != [2 * h, 2 * w] {
        return Err(PyValueError::new_err(format!(
            "khat must be ({}, {}) for {h}x{w} images, got {:?}",
            2 * h,
            2 * w,
            khat.shape()
        )));
    }
    no_overlap(py, images.as_any(), out.as_any())?;
    no_overlap(py, khat.as_any(), out.as_any())?;
    let t = threads_of(threads)?;
    let kh = c_slice("khat", &khat)?;
    let x = c_slice("images", &images)?;
    let y = c_slice_mut("out", &mut out)?;
    py.detach(|| apply_khat_into((h, w), kh, x, y, t))
        .map_err(err)
}

#[cfg(feature = "cuda")]
mod cuda {
    use super::super::super::plane::err;
    use crate::backend::cuda::nufft;
    use crate::backend::cuda::nufft::toeplitz as toep;
    use crate::kernels::nufft::Geometry;
    use pyo3::prelude::*;

    fn geo(h: usize, w: usize) -> PyResult<Geometry> {
        Geometry::owner_default(h, w).map_err(err)
    }

    /// `(scratch bytes, cuFFT work bytes)` the device kernel build of `m` samples needs.
    #[pyfunction]
    fn nufft2d_cuda_toeplitz_kernel_bytes(
        device: i32,
        m: usize,
        height: usize,
        width: usize,
    ) -> PyResult<(usize, usize)> {
        let g = geo(height, width)?;
        let sc = toep::Scratch::new(&g, m).map_err(err)?;
        let l = nufft::launch(device, 0).map_err(err)?;
        let wb = toep::kernel_work_bytes(&l, device, &g).map_err(err)?;
        Ok((sc.bytes, wb))
    }

    /// The kernel DFT of the device trajectory `traj` (`(2, m)` float32) into `khat` (`(2H, 2W)`
    /// complex64), `weights` `(m,)` float32 or 0; `scratch` and `work` of the sizes
    /// `nufft2d_cuda_toeplitz_kernel_bytes` gives. Waits once, for the trajectory check.
    #[pyfunction]
    #[pyo3(signature = (device, stream, traj, m, height, width, scratch, work, work_bytes, khat, weights=0))]
    #[allow(clippy::too_many_arguments)]
    fn nufft2d_cuda_toeplitz_kernel(
        py: Python<'_>,
        device: i32,
        stream: u64,
        traj: u64,
        m: usize,
        height: usize,
        width: usize,
        scratch: u64,
        work: u64,
        work_bytes: usize,
        khat: u64,
        weights: u64,
    ) -> PyResult<()> {
        let g = geo(height, width)?;
        let job = toep::KernelJob {
            traj,
            m,
            weights,
            scratch,
            work: (work, work_bytes),
            khat,
        };
        py.detach(|| toep::build_kernel(device, stream, &g, &job))
            .map_err(err)
    }

    /// cuFFT work bytes `nufft2d_cuda_toeplitz_apply` needs for `items` `(height, width)` images.
    #[pyfunction]
    fn nufft2d_cuda_toeplitz_apply_work_bytes(
        device: i32,
        height: usize,
        width: usize,
        items: usize,
    ) -> PyResult<usize> {
        let l = toep::launch(device, 0).map_err(err)?;
        toep::apply_work_bytes(&l, device, (height, width), items).map_err(err)
    }

    /// `A^H W A` of `items` images `src` `(items, H, W)` complex64 into `dst` with the kernel DFT
    /// `khat` `(2H, 2W)`; `grid` holds `items` `(2H, 2W)` complex64 grids. Only enqueues.
    #[pyfunction]
    #[allow(clippy::too_many_arguments)]
    fn nufft2d_cuda_toeplitz_apply(
        py: Python<'_>,
        device: i32,
        stream: u64,
        khat: u64,
        height: usize,
        width: usize,
        src: u64,
        dst: u64,
        grid: u64,
        items: usize,
        work: u64,
        work_bytes: usize,
    ) -> PyResult<()> {
        geo(height, width)?;
        py.detach(|| {
            let l = toep::launch(device, stream)?;
            let io = (src, dst);
            let wk = (work, work_bytes);
            toep::apply(&l, device, (height, width), items, io, grid, khat, wk)
        })
        .map_err(err)
    }

    pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_function(wrap_pyfunction!(nufft2d_cuda_toeplitz_kernel_bytes, m)?)?;
        m.add_function(wrap_pyfunction!(nufft2d_cuda_toeplitz_kernel, m)?)?;
        m.add_function(wrap_pyfunction!(nufft2d_cuda_toeplitz_apply_work_bytes, m)?)?;
        m.add_function(wrap_pyfunction!(nufft2d_cuda_toeplitz_apply, m)?)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "cuda")]
    cuda::register(m)?;
    m.add_function(wrap_pyfunction!(nufft2d_toeplitz_kernel, m)?)?;
    m.add_function(wrap_pyfunction!(nufft2d_toeplitz_apply_into, m)?)
}
