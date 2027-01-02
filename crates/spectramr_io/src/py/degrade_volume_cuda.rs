//! CUDA bindings of the volume degradations (`--features cuda`), the device siblings of
//! `degrade_volume_into`: `gpu_degrade_volume_workspace(axis, shape, dtype, device, theta,
//! master_seed, geometry, options=None, inputs=None)` and `gpu_degrade_volume(axis, device, stream,
//! x, out, shape, dtype, theta, master_seed, geometry, workspace, options=None, inputs=None, status=None, record=None)` on
//! `(B, C, D, H, W)` complex64 or float32 CUDA tensors. `inputs` are host arrays, as for
//! `gpu_degrade`, and so are `status` and `record`; injected draws are the host call's.

use super::cuda_arg::{at_least, buf, record_of, typestr_of};
use super::degrade::opts_of;
use super::degrade_inputs::inputs_of;
use super::degrade_volume::geometry_of;
use super::plane::err;
use crate::backend::cuda::degrade as cuda;
use crate::degrade::volume::VolumeCall;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn shape5(shape: &[usize]) -> PyResult<[usize; 5]> {
    shape.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "x must be 5-D (B, C, D, H, W), got shape {shape:?}"
        ))
    })
}

fn real_of(dtype: &str) -> PyResult<bool> {
    match dtype {
        "complex64" => Ok(false),
        "float32" => Ok(true),
        d => Err(PyValueError::new_err(format!(
            "the CUDA volume stage takes complex64 or float32, got {d}"
        ))),
    }
}

#[pyfunction]
#[pyo3(signature = (axis, shape, dtype, device, theta, master_seed, geometry, options=None, inputs=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_degrade_volume_workspace(
    py: Python<'_>,
    axis: &str,
    shape: Vec<usize>,
    dtype: &str,
    device: i32,
    theta: f64,
    master_seed: Option<i128>,
    geometry: &Bound<'_, PyDict>,
    options: Option<&Bound<'_, PyDict>>,
    inputs: Option<&Bound<'_, PyDict>>,
) -> PyResult<usize> {
    let geom = geometry_of(geometry)?;
    let call = VolumeCall {
        name: axis,
        shape: shape5(&shape)?,
        theta,
        master_seed,
        threads: 1,
        geometry: &geom,
    };
    let (opts, inputs) = (opts_of(options)?, inputs_of(inputs)?);
    let real = real_of(dtype)?;
    // The host plan runs here too: without the GIL.
    py.detach(|| cuda::volume_workspace(&call, real, device, &opts, &inputs))
        .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (axis, device, stream, x, out, shape, dtype, theta, master_seed, geometry, workspace, options=None, inputs=None, status=None, record=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_degrade_volume(
    py: Python<'_>,
    axis: &str,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    dtype: &str,
    theta: f64,
    master_seed: Option<i128>,
    geometry: &Bound<'_, PyDict>,
    workspace: &Bound<'_, PyAny>,
    options: Option<&Bound<'_, PyDict>>,
    inputs: Option<&Bound<'_, PyDict>>,
    status: Option<&Bound<'_, PyAny>>,
    record: Option<(Bound<'_, PyAny>, i32, i32)>,
) -> PyResult<()> {
    let real = real_of(dtype)?;
    let shape = shape5(&shape)?;
    let ty = typestr_of(dtype)?;
    let ty = Some(ty.as_str());
    let need = shape.iter().product::<usize>() * if real { 4 } else { 8 };
    let xb = at_least(buf(x, "x", device, ty)?, need, "x")?;
    let ob = at_least(buf(out, "out", device, ty)?, need, "out")?;
    let ws = buf(workspace, "workspace", device, Some("|u1"))?;
    let st = match status {
        Some(t) => at_least(
            buf(t, "status", device, Some("<i4"))?,
            4 * shape[0],
            "status",
        )?,
        None => 0,
    };
    let buffers = cuda::Buffers {
        x: xb,
        out: ob,
        workspace: (ws.ptr, ws.bytes),
        status: st,
        record: record_of(record, device)?,
    };
    let geom = geometry_of(geometry)?;
    let call = VolumeCall {
        name: axis,
        shape,
        theta,
        master_seed,
        threads: 1,
        geometry: &geom,
    };
    let (opts, inputs) = (opts_of(options)?, inputs_of(inputs)?);
    py.detach(|| cuda::apply_volume(&call, real, (device, stream), buffers, &opts, &inputs))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_degrade_volume_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade_volume, m)?)
}
