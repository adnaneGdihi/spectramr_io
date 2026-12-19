//! CUDA binding of one planned twin call (`--features cuda`), the device sibling of
//! `degrade_twin_into`: `gpu_degrade_twin(device, stream, x, out, shape, stages, levels,
//! master_seed, workspace, b0_field=None, pe_shift=None, mask=None)` on complex64 `(slices, C, PE,
//! RO)` CUDA tensors. The side outputs land in the given float32 tensors (`(slices, PE, RO)` for
//! the field and the shift, `(PE,)` for the mask); it returns `(b0_fired, mask_fired)`, which the
//! host knows from the schedule, so nothing waits for the device. Markers are host-only.

use super::super::degrade::TwinPlan;
use super::cuda_arg::{at_least, buf};
use super::degrade::opts_of;
use super::plane::err;
use crate::backend::cuda::degrade::{self as cuda, Buffers, DevSide};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn shape4(shape: &[usize]) -> PyResult<[usize; 4]> {
    shape.try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "x must be 4-D (slices, C, PE, RO), got shape {shape:?}"
        ))
    })
}

/// Workspace bytes of one planned twin call of `shape` on `device`.
#[pyfunction]
fn gpu_degrade_twin_workspace(shape: Vec<usize>, device: i32) -> PyResult<usize> {
    cuda::twin_plan_workspace(shape4(&shape)?, device)
        .map(|l| l.bytes)
        .map_err(err)
}

#[pyfunction]
#[pyo3(signature = (device, stream, x, out, shape, stages, levels, master_seed, workspace, b0_field=None, pe_shift=None, mask=None))]
#[allow(clippy::too_many_arguments)]
fn gpu_degrade_twin(
    py: Python<'_>,
    device: i32,
    stream: u64,
    x: &Bound<'_, PyAny>,
    out: &Bound<'_, PyAny>,
    shape: Vec<usize>,
    stages: Vec<(String, f64)>,
    levels: &Bound<'_, PyDict>,
    master_seed: i128,
    workspace: &Bound<'_, PyAny>,
    b0_field: Option<&Bound<'_, PyAny>>,
    pe_shift: Option<&Bound<'_, PyAny>>,
    mask: Option<&Bound<'_, PyAny>>,
) -> PyResult<(bool, bool)> {
    let shape = shape4(&shape)?;
    let [b, _, h, w] = shape;
    let need = 8 * shape.iter().product::<usize>();
    let c8 = Some("<c8");
    let xb = at_least(buf(x, "x", device, c8)?, need, "x")?;
    let ob = at_least(buf(out, "out", device, c8)?, need, "out")?;
    let ws = buf(workspace, "workspace", device, Some("|u1"))?;
    let side_buf = |t: Option<&Bound<'_, PyAny>>, what: &str, bytes: usize| -> PyResult<u64> {
        match t {
            None => Ok(0),
            Some(t) => at_least(buf(t, what, device, Some("<f4"))?, bytes, what),
        }
    };
    let side = DevSide {
        b0_hz: side_buf(b0_field, "b0_field", 4 * b * h * w)?,
        pe: side_buf(pe_shift, "pe_shift", 4 * b * h * w)?,
        mask: side_buf(mask, "mask", 4 * h)?,
    };
    let plan = TwinPlan {
        stages,
        levels: opts_of(Some(levels))?,
    };
    let bufs = Buffers {
        x: xb,
        out: ob,
        workspace: (ws.ptr, ws.bytes),
        status: 0,
        record: (0, 0, 0),
    };
    let fired = py
        .detach(|| {
            cuda::apply_twin_plan_side(shape, &plan, master_seed, (device, stream), bufs, &side)
        })
        .map_err(err)?;
    Ok((fired.b0, fired.mask))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_degrade_twin_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_degrade_twin, m)?)
}
