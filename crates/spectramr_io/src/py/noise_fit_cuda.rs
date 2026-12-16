//! CUDA binding of the noise-covariance fit (`--features cuda`): `data_ptr()` integers plus torch's
//! ordinal and `cuda_stream`; `spectramr_io.noise_fit` checks devices and dtypes and owns the
//! workspace and output tensors. `gpu_init` must run first.

use super::cuda_arg::{c64, workspace as work};
use super::noise_fit::{info, settings};
use super::plane::{err, threads_of};
use crate::backend::cuda::noisefit as cuda;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Workspace bytes of a fit of complex64 k-space `shape` `(S, C, H, W)` on `device`.
#[pyfunction]
#[pyo3(signature = (shape, device, stream, acs_size=24, kernel_size=6))]
fn gpu_noise_fit_workspace(
    shape: [usize; 4],
    device: i32,
    stream: u64,
    acs_size: usize,
    kernel_size: usize,
) -> PyResult<usize> {
    let (_, cal) = settings("band", (acs_size, kernel_size), (0.95, 0.02))?;
    cuda::workspace(
        (shape[0], shape[1], shape[2], shape[3]),
        &cal,
        device,
        stream,
    )
    .map_err(err)
}

/// `fit_scan_covariance` of the complex64 `(S, C, H, W)` device tensor at `kspace`, the `(C, C)`
/// complex64 result written to the device tensor at `out`, enqueued on `stream`; returns what it
/// measured. Two small downloads synchronise the stream (see `backend/cuda/noisefit`).
#[pyfunction]
#[pyo3(signature = (device, stream, kspace, out, shape, support, workspace, policy="band", acs_size=24, kernel_size=6, eigen_threshold=0.95, sigma_threshold=0.02, max_condition=1e6, threads=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_noise_fit<'py>(
    py: Python<'py>,
    device: i32,
    stream: u64,
    kspace: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: [usize; 4],
    support: Vec<bool>,
    workspace: &Bound<'_, PyAny>,
    policy: &str,
    acs_size: usize,
    kernel_size: usize,
    eigen_threshold: f64,
    sigma_threshold: f64,
    max_condition: f64,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let (policy, cal) = settings(
        policy,
        (acs_size, kernel_size),
        (eigen_threshold, sigma_threshold),
    )?;
    let t = threads_of(threads)?;
    let kspace = c64(
        kspace,
        "kspace",
        device,
        shape.iter().product::<usize>() * 8,
    )?;
    let out = c64(out, "out", device, shape[1] * shape[1] * 8)?;
    let ws = work(workspace, device)?;
    let fit = py
        .detach(|| {
            cuda::fit_device(
                (shape[0], shape[1], shape[2], shape[3]),
                &support,
                policy,
                &cal,
                max_condition,
                (device, stream),
                (kspace, out),
                ws,
                t,
            )
        })
        .map_err(err)?;
    info(py, &fit, "cuda")
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_noise_fit_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_noise_fit, m)?)
}
