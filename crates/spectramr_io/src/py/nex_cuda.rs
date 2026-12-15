//! CUDA binding of the registered NEX average (`--features cuda`): `data_ptr()` integers plus
//! torch's ordinal and `cuda_stream`; `spectramr_io.nex` checks devices and dtypes and owns the
//! workspace and output tensors. `gpu_init` must run first.

use super::cuda_arg::{c64, workspace as work};
use super::nex::info;
use super::plane::err;
use crate::backend::cuda::nex as cuda;
use crate::kernels::repetition::nex::Registration;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Workspace bytes of the average of `n` complex64 repetitions of `shape` `(S, C, H, W)`.
#[pyfunction]
fn gpu_nex_workspace(n: usize, shape: [usize; 4], device: i32, stream: u64) -> PyResult<usize> {
    cuda::workspace(n, shape, device, stream).map_err(err)
}

/// The registered phase-aligned mean of the complex64 device tensors at `reps` into `out`,
/// enqueued on `stream`; returns the shifts and window. One small download of the shifts
/// synchronises the stream (see `backend/cuda/nex`).
#[pyfunction]
#[pyo3(signature = (device, stream, reps, out, shape, workspace, registration="translation"))]
#[allow(clippy::too_many_arguments)]
fn gpu_nex_average<'py>(
    py: Python<'py>,
    device: i32,
    stream: u64,
    reps: Vec<Bound<'py, PyAny>>,
    out: &Bound<'py, PyAny>,
    shape: [usize; 4],
    workspace: &Bound<'py, PyAny>,
    registration: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let reg = Registration::parse(registration).map_err(err)?;
    let bytes = shape.iter().product::<usize>() * 8;
    let reps = reps
        .iter()
        .enumerate()
        .map(|(i, r)| c64(r, &format!("reps[{i}]"), device, bytes))
        .collect::<PyResult<Vec<u64>>>()?;
    let out = c64(out, "out", device, bytes)?;
    let ws = work(workspace, device)?;
    let (shifts, window) = py
        .detach(|| cuda::average_device(&reps, shape, reg, (device, stream), out, ws))
        .map_err(err)?;
    info(py, &shifts, window, "cuda")
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_nex_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_nex_average, m)?)
}
