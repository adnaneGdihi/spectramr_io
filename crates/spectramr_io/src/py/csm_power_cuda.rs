//! CUDA binding of the power-iteration coil maps (`--features cuda`): `data_ptr()` integers plus
//! torch's ordinal and `cuda_stream`; `spectramr_io.csm` checks devices and dtypes and owns the
//! start, workspace and output tensors. `gpu.init()` must run first.

use super::plane::err;
use crate::backend::cuda::power_iter as cuda;
use crate::coils::calibrated::{Calibrated, Method};
use crate::coils::power_iter::PowerIter;
use pyo3::prelude::*;

/// Workspace bytes of the maps of complex64 `shape` `(B, C, H, W)` k-space.
#[pyfunction]
fn gpu_csm_power_workspace(shape: [usize; 4], device: i32, stream: u64) -> PyResult<usize> {
    cuda::workspace(shape, device, stream).map_err(err)
}

/// The maps of the complex64 device k-space at `kspace` into `out`, from the start at `start`
/// (`(B, H, W, C)`), enqueued on `stream`; never synchronises.
#[pyfunction]
#[pyo3(signature = (device, stream, kspace, start, out, shape, workspace, workspace_bytes, kernel_size=7, num_iter=10))]
#[allow(clippy::too_many_arguments)]
fn gpu_csm_power_iter(
    py: Python<'_>,
    device: i32,
    stream: u64,
    kspace: u64,
    start: u64,
    out: u64,
    shape: [usize; 4],
    workspace: u64,
    workspace_bytes: usize,
    kernel_size: usize,
    num_iter: usize,
) -> PyResult<()> {
    let p = PowerIter {
        kernel_size,
        num_iter,
    };
    py.detach(|| {
        cuda::power_iter_device(
            (kspace, start, out),
            shape,
            &p,
            (device, stream),
            (workspace, workspace_bytes),
        )
    })
    .map_err(err)
}

fn calibrated(
    method: &str,
    log_scaled: bool,
    acs: (usize, usize),
    kernel_size: usize,
    eps: f64,
) -> PyResult<Calibrated> {
    Ok(Calibrated {
        method: Method::named(method).map_err(err)?,
        acs,
        log_scaled,
        kernel_size,
        eigen_threshold: 0.95,
        eps,
    })
}

/// Workspace bytes of `method`'s calibrated maps of complex64 `shape` `(B, C, H, W)` k-space.
#[pyfunction]
fn gpu_csm_calibrated_workspace(
    shape: [usize; 4],
    method: &str,
    device: i32,
    stream: u64,
) -> PyResult<usize> {
    let cal = calibrated(method, false, (24, 24), 6, 1e-8)?;
    cuda::calibrated_workspace(shape, &cal, device, stream).map_err(err)
}

/// `estimate_smaps_calibrated(..., method=)` on the device: `power_iter` (the maps of
/// [`gpu_csm_power_iter`] confined to the ACS, decompressed when `log_scaled`, unit-RSS normalised,
/// in the same kernels) or `rss`; `espirit` raises. Never synchronises; `start` is read by
/// `power_iter` only. The workspace is [`gpu_csm_calibrated_workspace`]'s.
#[pyfunction]
#[pyo3(signature = (device, stream, kspace, start, out, shape, workspace, workspace_bytes, method, log_scaled, acs_size=(24, 24), kernel_size=6, eps=1e-8))]
#[allow(clippy::too_many_arguments)]
fn gpu_csm_calibrated(
    py: Python<'_>,
    device: i32,
    stream: u64,
    kspace: u64,
    start: u64,
    out: u64,
    shape: [usize; 4],
    workspace: u64,
    workspace_bytes: usize,
    method: &str,
    log_scaled: bool,
    acs_size: (usize, usize),
    kernel_size: usize,
    eps: f64,
) -> PyResult<()> {
    let cal = calibrated(method, log_scaled, acs_size, kernel_size, eps)?;
    py.detach(|| {
        cuda::calibrated_device(
            (kspace, start, out),
            shape,
            &cal,
            (device, stream),
            (workspace, workspace_bytes),
        )
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_csm_power_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_csm_power_iter, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_csm_calibrated_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_csm_calibrated, m)?)
}
