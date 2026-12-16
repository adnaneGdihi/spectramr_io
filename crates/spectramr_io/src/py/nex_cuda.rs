//! CUDA binding of the registered NEX average (`--features cuda`): `data_ptr()` integers plus
//! torch's ordinal and `cuda_stream`; `spectramr_io.nex` checks devices and dtypes and owns the
//! workspace and output tensors. `gpu_init` must run first.

use super::cuda_arg::{c64, workspace as work};
use super::nex::info;
use super::plane::err;
use crate::backend::cuda::nex as cuda;
use crate::kernels::repetition::combine::{Combine, Mode};
use crate::kernels::repetition::nex::Registration;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Workspace bytes of the average of `n` complex64 repetitions of `shape` `(S, C, H, W)`.
#[pyfunction]
fn gpu_nex_workspace(n: usize, shape: [usize; 4], device: i32, stream: u64) -> PyResult<usize> {
    cuda::workspace(n, shape, device, stream).map_err(err)
}

/// `_average_reps` of the complex64 device tensors at `reps` into `out` (arguments as
/// `nex_average_cpu`), enqueued on `stream`; returns the shifts and window. Estimated shifts come
/// back in one small download that synchronises the stream (see `backend/cuda/nex`).
#[pyfunction]
#[pyo3(signature = (
    device, stream, reps, out, shape, workspace, registration="translation", shifts=None,
    exclude_index=None, mode="phase_aligned_mean", pair_position=0
))]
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
    shifts: Option<Vec<(f64, f64)>>,
    exclude_index: Option<usize>,
    mode: &str,
    pair_position: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let reg = Registration::parse(registration).map_err(err)?;
    let spec = Combine {
        mode: Mode::parse(mode).map_err(err)?,
        exclude: exclude_index,
        pair_position,
        shifts: shifts.as_deref(),
    };
    let bytes = shape.iter().product::<usize>() * 8;
    let reps = reps
        .iter()
        .enumerate()
        .map(|(i, r)| c64(r, &format!("reps[{i}]"), device, bytes))
        .collect::<PyResult<Vec<u64>>>()?;
    let out = c64(out, "out", device, bytes)?;
    let ws = work(workspace, device)?;
    let (shifts, window) = py
        .detach(|| cuda::average_device(&reps, shape, (reg, &spec), (device, stream), out, ws))
        .map_err(err)?;
    info(py, &shifts, window, "cuda")
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_nex_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_nex_average, m)?)
}
