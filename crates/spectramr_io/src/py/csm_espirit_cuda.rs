//! CUDA binding of the calibrated ESPIRiT coil maps (`--features cuda`): `data_ptr()` integers
//! plus torch's ordinal and `cuda_stream`, over the ESPIRiT stage's kernels;
//! `spectramr_io.coil_entries` checks devices and dtypes and owns the workspace and output.
//! `gpu.init()` must run first.

use super::cuda_arg::record_of;
use super::plane::err;
use crate::backend::cuda::power_iter as cuda;
use crate::coils::calibrated::{Calibrated, Method};
use pyo3::prelude::*;

fn calibrated(acs: usize, kernel_size: usize, eigen_threshold: f64, eps: f64) -> Calibrated {
    Calibrated {
        method: Method::Espirit,
        acs: (acs, acs),
        log_scaled: false,
        kernel_size,
        eigen_threshold,
        eps,
    }
}

/// Workspace bytes of the ESPIRiT maps of complex64 `shape` `(B, C, H, W)` k-space.
#[pyfunction]
#[pyo3(signature = (shape, device, acs_size=24, kernel_size=6, eigen_threshold=0.95))]
fn gpu_csm_espirit_workspace(
    shape: [usize; 4],
    device: i32,
    acs_size: usize,
    kernel_size: usize,
    eigen_threshold: f64,
) -> PyResult<usize> {
    let cal = calibrated(acs_size, kernel_size, eigen_threshold, 1e-8);
    cuda::espirit_workspace(shape, &cal, device).map_err(err)
}

/// `estimate_smaps_calibrated(..., method="espirit")` on the linear complex64 device k-space at
/// `kspace` into `out`, unit coil RSS, enqueued on `stream`; never synchronises. `record` is
/// `gpu_status.reserve`'s `(tensor, op id, call id)`: the per-slice data checks of the stage fold
/// into it. The workspace is [`gpu_csm_espirit_workspace`]'s.
#[pyfunction]
#[pyo3(signature = (device, stream, kspace, out, shape, workspace, workspace_bytes, record, acs_size=24, kernel_size=6, eigen_threshold=0.95, eps=1e-8))]
#[allow(clippy::too_many_arguments)]
fn gpu_csm_espirit(
    py: Python<'_>,
    device: i32,
    stream: u64,
    kspace: u64,
    out: u64,
    shape: [usize; 4],
    workspace: u64,
    workspace_bytes: usize,
    record: (Bound<'_, PyAny>, i32, i32),
    acs_size: usize,
    kernel_size: usize,
    eigen_threshold: f64,
    eps: f64,
) -> PyResult<()> {
    let cal = calibrated(acs_size, kernel_size, eigen_threshold, eps);
    let record = record_of(Some(record), device)?;
    py.detach(|| {
        cuda::espirit_device(
            (kspace, out),
            shape,
            &cal,
            (device, stream),
            (workspace, workspace_bytes),
            record,
        )
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_csm_espirit_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_csm_espirit, m)?)
}
