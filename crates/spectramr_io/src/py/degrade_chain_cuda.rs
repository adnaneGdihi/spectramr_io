//! CUDA degradation-chain bindings (`--features cuda`), beside `degrade_cuda`: the workspace of a
//! chain of `[(axis, theta[, options]), ...]` links and the chain on a CUDA batch, `|y|` into a float32
//! `out`. `spectramr_io.gpu_chain` checks devices, dtypes and contiguity and owns the workspace.
//! The links are those of a validated `DegradationChain`; `gpu_init` must have run.

use super::cuda_arg::{at_least, buf, record_of, typestr_of};
use super::degrade_chain::links_of;
use super::degrade_inputs::inputs_of;
use super::plane::err;
use crate::backend::cuda::degrade::{self as cuda, ChainBuffers};
use crate::degrade::LinkRef;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn real_of(dtype: &str) -> PyResult<bool> {
    match dtype {
        "complex64" => Ok(false),
        "float32" => Ok(true),
        d => Err(PyValueError::new_err(format!(
            "the CUDA chain takes complex64 or float32, got {d}"
        ))),
    }
}

fn shape4(shape: &[usize]) -> PyResult<[usize; 4]> {
    shape.try_into().map_err(|_| {
        PyValueError::new_err(format!("x must be 4-D (B, C, H, W), got shape {shape:?}"))
    })
}

/// Workspace bytes of the chain `links` on a `shape` batch of `dtype` on `device`.
#[pyfunction]
#[pyo3(signature = (links, shape, dtype, device, master_seed, inputs=None))]
fn gpu_degrade_chain_workspace(
    links: Vec<Bound<'_, PyAny>>,
    shape: Vec<usize>,
    dtype: &str,
    device: i32,
    master_seed: i128,
    inputs: Option<&Bound<'_, PyDict>>,
) -> PyResult<usize> {
    let owned = links_of(&links)?;
    let links: Vec<LinkRef> = owned.iter().map(|l| l.as_ref()).collect();
    let given = inputs_of(inputs)?;
    cuda::chain_workspace(
        &links,
        shape4(&shape)?,
        real_of(dtype)?,
        device,
        master_seed,
        given.as_slice(),
    )
    .map(|l| l.bytes)
    .map_err(err)
}

/// The chain `links` on the CUDA tensor `x` into the float32 tensor `out` (same shape, not
/// overlapping `x`), each link seeded from `master_seed` as `degrade_into` seeds it, enqueued on
/// `stream`. `status` and `record` are the single-link call's, for links that report status.
#[pyfunction]
#[pyo3(signature = (links, device, stream, x, out, shape, dtype, master_seed, workspace, inputs=None, status=None, record=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_degrade_chain(
    py: Python<'_>,
    links: Vec<Bound<'_, PyAny>>,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    dtype: &str,
    master_seed: i128,
    workspace: &Bound<'_, PyAny>,
    inputs: Option<&Bound<'_, PyDict>>,
    status: Option<&Bound<'_, PyAny>>,
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let real = real_of(dtype)?;
    let n = shape.iter().product::<usize>();
    let xb = at_least(
        buf(x, "x", device, Some(&typestr_of(dtype)?))?,
        n * if real { 4 } else { 8 },
        "x",
    )?;
    let ob = at_least(
        buf(out, "out", device, Some(&typestr_of("float32")?))?,
        4 * n,
        "out",
    )?;
    let ws = buf(workspace, "workspace", device, Some("|u1"))?;
    let b = *shape.first().unwrap_or(&0);
    let st = match status {
        Some(t) => at_least(buf(t, "status", device, Some("<i4"))?, 4 * b, "status")?,
        None => 0,
    };
    let shape = shape4(&shape)?;
    let given = inputs_of(inputs)?;
    let bufs = ChainBuffers {
        x: xb,
        out: ob,
        workspace: (ws.ptr, ws.bytes),
        status: st,
        record: record_of(record, device)?,
    };
    let owned = links_of(&links)?;
    let links: Vec<LinkRef> = owned.iter().map(|l| l.as_ref()).collect();
    py.detach(|| {
        cuda::apply_chain(
            &links,
            shape,
            real,
            (device, stream),
            bufs,
            master_seed,
            given.as_slice(),
        )
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_degrade_chain_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade_chain, m)?)
}
