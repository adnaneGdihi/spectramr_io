//! CUDA bindings of the sliding-window halves (`--features cuda`): `data_ptr()` integers plus
//! torch's ordinal and `cuda_stream`; `spectramr_io.window` checks devices, dtypes and contiguity
//! and owns every tensor. `gpu_init` must run first. Nothing here synchronises.

use super::plane::err;
use crate::backend::cuda::window as cuda;
use crate::core::dtype::DType;
use crate::kernels::window::{Blend, Plan};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

fn dtype(name: &str) -> PyResult<DType> {
    DType::from_torch_name(name).ok_or_else(|| {
        PyTypeError::new_err(format!("{name} is not a dtype the device windows know"))
    })
}

fn plan(size: &[usize], roi: &[usize], overlap: f64) -> PyResult<Plan> {
    Plan::new(size, roi, overlap).map_err(err)
}

/// Windows `first .. first + count` of the device volume at `x` into the device batch at `out`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_window_extract(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: u64,
    out: u64,
    itemsize: usize,
    batch: usize,
    channels: usize,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
    first: usize,
    count: usize,
) -> PyResult<()> {
    let p = plan(&size, &roi, overlap)?;
    let bc = [batch, channels];
    py.detach(|| cuda::extract(&p, (device, stream), (x, out), itemsize, bc, (first, count)))
        .map_err(err)
}

/// The float32 window weight of `roi` under `mode` into the device tensor at `out`.
#[pyfunction]
fn gpu_window_weight(
    device: i32,
    stream: u64,
    out: u64,
    roi: Vec<usize>,
    mode: &str,
) -> PyResult<()> {
    let blend = Blend::parse(mode).map_err(err)?;
    cuda::weight(&plan(&roi, &roi, 0.0)?, blend, (device, stream), out).map_err(err)
}

/// Blend the device predictions at `pred` into the device accumulator at `acc`; the dtypes are
/// torch's names (`"torch.float32"`).
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_window_accumulate(
    py: Python<'_>,
    device: i32,
    stream: u64,
    acc: u64,
    pred: u64,
    weight: u64,
    acc_dtype: &str,
    pred_dtype: &str,
    batch: usize,
    channels: usize,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
    first: usize,
    count: usize,
) -> PyResult<()> {
    let p = plan(&size, &roi, overlap)?;
    let dt = (dtype(acc_dtype)?, dtype(pred_dtype)?);
    let bc = [batch, channels];
    py.detach(|| {
        cuda::accumulate(
            &p,
            (device, stream),
            (acc, pred, weight),
            dt,
            bc,
            (first, count),
        )
    })
    .map_err(err)
}

/// `acc /= max(count, 1e-8)` in place over `planes` device volumes.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn gpu_window_finish(
    py: Python<'_>,
    device: i32,
    stream: u64,
    acc: u64,
    weight: u64,
    acc_dtype: &str,
    planes: usize,
    size: Vec<usize>,
    roi: Vec<usize>,
    overlap: f64,
) -> PyResult<()> {
    let p = plan(&size, &roi, overlap)?;
    let d = dtype(acc_dtype)?;
    py.detach(|| cuda::finish(&p, (device, stream), (acc, weight), d, planes))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_window_extract, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_window_weight, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_window_accumulate, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_window_finish, m)?)
}
