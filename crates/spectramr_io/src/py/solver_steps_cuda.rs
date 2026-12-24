//! Bindings of the solves that ask for a denoiser between two iterations, on CUDA (`--features
//! cuda`). The tensors, the workspace included, are the caller's and must outlive the object.

use super::plane::err;
use super::solvers::{Call, checked};
use super::solvers_cuda::tensors;
use crate::backend::cuda::solvers::{DeviceSolve, denoised_bytes};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Bytes of the workspace [`GpuSolverSteps`] needs for this call.
#[pyfunction]
#[pyo3(signature = (device, name, call, ptrs, params=None))]
fn gpu_solver_steps_workspace(
    py: Python<'_>,
    device: i32,
    name: &str,
    call: Call,
    ptrs: &Bound<'_, PyDict>,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<usize> {
    let ((shape, p), t) = (checked(name, &call, params)?, tensors(ptrs)?);
    py.detach(|| denoised_bytes(device, name, &shape, &p, &t))
        .map_err(err)
}

/// One solve in steps over the workspace `(address, bytes)`; `frame` is `(ordinal, stream)` and must
/// be the same in every call.
#[pyclass(module = "spectramr_io")]
struct GpuSolverSteps {
    inner: DeviceSolve,
}

#[pymethods]
impl GpuSolverSteps {
    #[new]
    #[pyo3(signature = (frame, name, call, ptrs, work, params=None))]
    fn new(
        py: Python<'_>,
        frame: (i32, u64),
        name: &str,
        call: Call,
        ptrs: &Bound<'_, PyDict>,
        work: (u64, usize),
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let ((shape, p), t) = (checked(name, &call, params)?, tensors(ptrs)?);
        py.detach(|| DeviceSolve::start(frame, name, &shape, &p, &t, work))
            .map(|inner| GpuSolverSteps { inner })
            .map_err(err)
    }

    /// The address of the image to denoise, which moves from step to step.
    #[getter]
    fn point(&mut self) -> u64 {
        self.inner.point()
    }

    #[getter]
    fn running(&self) -> bool {
        self.inner.running()
    }

    /// Goes on with what the point holds; whether another step is due.
    fn step(&mut self, py: Python<'_>, frame: (i32, u64)) -> PyResult<bool> {
        let inner = &mut self.inner;
        py.detach(|| inner.step(frame)).map_err(err)
    }

    /// The iterate into the tensor at `out`; it completes the record.
    fn finish(&mut self, py: Python<'_>, frame: (i32, u64), out: u64) -> PyResult<()> {
        let inner = &mut self.inner;
        py.detach(|| inner.finish(frame, out)).map_err(err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(gpu_solver_steps_workspace, m)?)?;
    m.add_class::<GpuSolverSteps>()
}
