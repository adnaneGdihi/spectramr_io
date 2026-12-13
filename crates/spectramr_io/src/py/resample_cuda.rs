//! CUDA binding of `resample_into` (`--features cuda`): the `Resample` stage's kernels on device
//! tensors, called as a function. `spectramr_io.resample_ops` passes torch's ordinal and
//! `cuda_stream`, owns the output and workspace tensors and checks devices; every tensor's device,
//! dtype, contiguity and bytes are checked here again. `gpu_init` must run first.

use super::cuda_arg::{Buf, buf, typestr_of};
use super::grid_arg::grid_of;
use super::plane::err;
use crate::backend::cuda::transforms::resample_fn::{Plan, grid_into};
use crate::core::dtype::DType;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

fn plan_of(
    shapes: ([usize; 4], [usize; 4]),
    (src, dst): (&[f64], &[f64]),
    interpolation: &str,
    dtype: &str,
    (default, chain): (f64, usize),
) -> PyResult<Plan> {
    let d = DType::from_name(dtype)
        .ok_or_else(|| PyValueError::new_err(format!("unknown dtype {dtype:?}")))?;
    let (src, dst) = (grid_of("src_grid", src)?, grid_of("dst_grid", dst)?);
    Plan::new(shapes, (&src, &dst), interpolation, d, (default, chain)).map_err(err)
}

/// Workspace bytes of `resample_into` of a tensor `x_shape` `(C, X, Y, Z)` onto `out_shape`.
#[pyfunction]
#[pyo3(signature = (x_shape, out_shape, src_grid, dst_grid, interpolation, dtype, default=0.0, chain=0))]
#[allow(clippy::too_many_arguments)]
fn gpu_resample_grid_workspace(
    x_shape: [usize; 4],
    out_shape: [usize; 4],
    src_grid: Vec<f64>,
    dst_grid: Vec<f64>,
    interpolation: &str,
    dtype: &str,
    default: f64,
    chain: usize,
) -> PyResult<usize> {
    let shapes = (x_shape, out_shape);
    let p = plan_of(
        shapes,
        (&src_grid, &dst_grid),
        interpolation,
        dtype,
        (default, chain),
    )?;
    Ok(p.workspace())
}

fn exact(b: Buf, bytes: usize, what: &str) -> PyResult<u64> {
    if b.bytes != bytes {
        return Err(PyValueError::new_err(format!(
            "{what}: the tensor holds {} bytes, the call needs {bytes}",
            b.bytes
        )));
    }
    Ok(b.ptr)
}

/// `resample_into` of the `(C, X, Y, Z)` device tensor `x` (on `src_grid`) onto `dst_grid` into
/// the tensor `out`, enqueued on `stream`; nothing is copied to the host or synchronised.
#[pyfunction]
#[pyo3(signature = (device, stream, x, out, x_shape, out_shape, src_grid, dst_grid, interpolation, dtype, workspace, default=0.0, chain=0))]
#[allow(clippy::too_many_arguments)]
fn gpu_resample_grid(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    x_shape: [usize; 4],
    out_shape: [usize; 4],
    src_grid: Vec<f64>,
    dst_grid: Vec<f64>,
    interpolation: &str,
    dtype: &str,
    workspace: &Bound<'_, PyAny>,
    default: f64,
    chain: usize,
) -> PyResult<()> {
    let shapes = (x_shape, out_shape);
    let p = plan_of(
        shapes,
        (&src_grid, &dst_grid),
        interpolation,
        dtype,
        (default, chain),
    )?;
    let ty = Some(typestr_of(dtype)?);
    let xp = exact(buf(x, "x", device, ty)?, p.in_bytes(), "x")?;
    let op = exact(buf(out, "out", device, ty)?, p.out_bytes(), "out")?;
    let ws = buf(workspace, "workspace", device, Some("|u1"))?;
    py.detach(|| grid_into(&p, (device, stream), (xp, op), (ws.ptr, ws.bytes)))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_resample_grid_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_resample_grid, m)?)
}
