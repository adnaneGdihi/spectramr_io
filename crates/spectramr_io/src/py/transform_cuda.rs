//! CUDA stage-transform bindings (`--features cuda`): `data_ptr()` integers plus torch's ordinal
//! and `cuda_stream`; `spectramr_io.gpu.transform` checks devices, dtypes and contiguity and owns
//! the workspace tensor. `gpu_init` must run first.

use super::super::core::meta::Meta;
use super::classes::stage_args::given_of;
use super::plane::err;
use crate::backend::cuda::transforms::{self as cuda, Call};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn shape5(shape: Vec<usize>) -> PyResult<[usize; 5]> {
    shape.as_slice().try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "x must be 5-D (B, C, X, Y, Z) float32, got shape {shape:?}"
        ))
    })
}

/// Each item's options as the plane reads a stage's (`given_of`: arrays, tuples and lists kept).
fn items_of(items: &[Bound<'_, PyDict>]) -> PyResult<Vec<Vec<(String, Meta)>>> {
    items.iter().map(given_of).collect()
}

/// The stage names the device runs.
#[pyfunction]
fn gpu_transform_ops() -> Vec<&'static str> {
    cuda::names()
}

/// Workspace bytes of stage `name` on a `shape` batch with these per-item options and stream
/// keys (a drawn stage's tables follow its draws) on `device`.
#[pyfunction]
#[pyo3(signature = (name, shape, items, device, image="input", seeds=None))]
fn gpu_transform_workspace(
    name: &str,
    shape: Vec<usize>,
    items: Vec<Bound<'_, PyDict>>,
    device: i32,
    image: &str,
    seeds: Option<Vec<u64>>,
) -> PyResult<usize> {
    let items = items_of(&items)?;
    let c = Call {
        name,
        shape: shape5(shape)?,
        items: &items,
        seeds: seeds.as_deref(),
        image,
    };
    cuda::workspace(&c, device).map(|l| l.bytes).map_err(err)
}

/// Stage `name` on the float32 device batch at `x` into `out` (same shape, not overlapping), item
/// `k` with `items[k]`'s options (its twin's) and stream key `seeds[k]`, enqueued on `stream`.
#[pyfunction]
#[pyo3(signature = (name, device, stream, x, out, shape, items, workspace, workspace_bytes, seeds=None, image="input", status=0, record=(0, 0, 0)))]
#[allow(clippy::too_many_arguments)]
fn gpu_transform(
    py: Python<'_>,
    name: &str,
    device: i32,
    stream: u64,
    x: u64,
    out: u64,
    shape: Vec<usize>,
    items: Vec<Bound<'_, PyDict>>,
    workspace: u64,
    workspace_bytes: usize,
    seeds: Option<Vec<u64>>,
    image: &str,
    status: u64,
    record: (u64, i32, i32),
) -> PyResult<()> {
    let items = items_of(&items)?;
    let shape = shape5(shape)?;
    py.detach(|| {
        let c = Call {
            name,
            shape,
            items: &items,
            seeds: seeds.as_deref(),
            image,
        };
        let ws = (workspace, workspace_bytes);
        cuda::apply_status(&c, (device, stream), (x, out), ws, (status, record))
    })
    .map_err(err)
}

/// `n` float64 normals of the stream `seed` from draw `start` into the device buffer `out`.
#[pyfunction]
fn gpu_normal64(
    py: Python<'_>,
    device: i32,
    stream: u64,
    seed: u64,
    start: u64,
    n: usize,
    out: u64,
) -> PyResult<()> {
    py.detach(|| cuda::normal64(device, stream, seed, start, n, out))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_transform_ops, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_normal64, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_transform_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_transform, m)?)
}
