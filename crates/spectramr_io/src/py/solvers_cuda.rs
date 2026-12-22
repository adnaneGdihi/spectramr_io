//! CUDA bindings of the solvers (`--features cuda`): `data_ptr()` integers plus torch's ordinal
//! and raw stream; `spectramr_io.solvers` checks devices, dtypes and contiguity and owns every
//! tensor, the workspace included. `gpu_init` must run first.

use super::plane::err;
use super::solvers::{Call, checked};
use crate::backend::cuda::solvers::{Tensors, solve, workspace_bytes};
use crate::solvers::space::Given;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The addresses of a call's tensors by name: kspace or adjoint, mask, stats, maps, x_init and x_ref, those
/// given, and the lists `outputs` and `arrays`.
fn tensors(d: &Bound<'_, PyDict>) -> PyResult<Tensors> {
    let mut t = Tensors::default();
    for (k, v) in d.iter() {
        let k: String = k.extract()?;
        match k.as_str() {
            "outputs" => t.outputs = v.extract()?,
            "arrays" => t.arrays = v.extract()?,
            _ => one(&mut t, &k, v.extract()?)?,
        }
    }
    Ok(t)
}

fn one(t: &mut Tensors, k: &str, v: u64) -> PyResult<()> {
    match k {
        "kspace" => t.y = Given::Kspace(v),
        "adjoint" => t.y = Given::Adjoint(v),
        "mask" => t.mask = v,
        "stats" => t.stats = v,
        "maps" => t.maps = Some(v),
        "x_init" => t.x_init = Some(v),
        "x_ref" => t.x_ref = Some(v),
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown solver tensor {k:?}"
            )));
        }
    }
    Ok(())
}

/// Bytes of the workspace [`gpu_solver_solve`] needs for this call.
#[pyfunction]
#[pyo3(signature = (device, name, call, ptrs, params=None))]
fn gpu_solver_workspace(
    py: Python<'_>,
    device: i32,
    name: &str,
    call: Call,
    ptrs: &Bound<'_, PyDict>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<usize> {
    let ((shape, p), t) = (checked(name, &call, params)?, tensors(ptrs)?);
    py.detach(|| workspace_bytes(device, name, &shape, &p, &t))
        .map_err(err)
}

/// Solves `name` into the tensors `outputs` and `stats` of `ptrs`, enqueued on `stream`, over the
/// workspace `(address, bytes)`.
#[pyfunction]
#[pyo3(signature = (frame, name, call, ptrs, work, params=None))]
fn gpu_solver_solve(
    py: Python<'_>,
    frame: (i32, u64),
    name: &str,
    call: Call,
    ptrs: &Bound<'_, PyDict>,
    work: (u64, usize),
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<()> {
    let ((shape, p), t) = (checked(name, &call, params)?, tensors(ptrs)?);
    py.detach(|| solve(frame, name, &shape, &p, &t, work))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_solver_workspace, m)?)?;
    m.add_function(wrap_pyfunction!(gpu_solver_solve, m)?)
}
