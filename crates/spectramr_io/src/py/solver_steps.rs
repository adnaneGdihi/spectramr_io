//! Bindings of the solves that ask for a denoiser between two iterations, on the host.

use super::plane::{err, threads_of};
use super::solvers::{C64Array, Call, checked};
use super::{c_slice, c_slice_mut};
use crate::solvers::denoised::host::HostSolve;
use crate::solvers::meta::Input;
use crate::solvers::run_cpu::Slices;
use crate::solvers::space::Given;
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyReadwriteArrayDyn};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// One solve in steps. `spectramr_io.solvers` shapes the arrays; it copies what it is given.
#[pyclass(module = "spectramr_io")]
struct SolverSteps {
    inner: HostSolve,
}

fn fill<T: Copy>(what: &str, from: &[T], to: &mut [T]) -> PyResult<()> {
    if from.len() != to.len() {
        return Err(PyValueError::new_err(format!(
            "{what} holds {} values, the solve has {}",
            to.len(),
            from.len()
        )));
    }
    to.copy_from_slice(from);
    Ok(())
}

#[pymethods]
impl SolverSteps {
    #[new]
    #[pyo3(signature = (name, call, data, mask, maps=None, x_init=None, params=None, threads=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        py: Python<'_>,
        name: &str,
        call: Call,
        data: C64Array<'_>,
        mask: PyReadonlyArrayDyn<'_, f32>,
        maps: Option<C64Array<'_>>,
        x_init: Option<C64Array<'_>>,
        params: Option<&Bound<'_, PyDict>>,
        threads: Option<usize>,
    ) -> PyResult<Self> {
        let (shape, p) = checked(name, &call, params)?;
        let t = threads_of(threads)?;
        let data = c_slice("data", &data)?;
        let slices = Slices {
            y: if shape.inputs.contains(&Input::Adjoint) {
                Given::Adjoint(data)
            } else {
                Given::Kspace(data)
            },
            maps: maps.as_ref().map(|a| c_slice("maps", a)).transpose()?,
            mask: c_slice("mask", &mask)?,
            x_init: x_init.as_ref().map(|a| c_slice("x_init", a)).transpose()?,
            x_ref: None,
            arrays: vec![],
        };
        py.detach(|| HostSolve::start(name, &shape, &p, &slices, t))
            .map(|inner| SolverSteps { inner })
            .map_err(err)
    }

    /// The image to denoise.
    fn point_into(
        &mut self,
        py: Python<'_>,
        mut out: PyReadwriteArrayDyn<'_, Complex<f32>>,
    ) -> PyResult<()> {
        let (inner, out) = (&mut self.inner, c_slice_mut("out", &mut out)?);
        py.detach(|| inner.point_into(out)).map_err(err)
    }

    #[getter]
    fn running(&self) -> bool {
        self.inner.running()
    }

    /// Goes on with the denoised image; whether another step is due.
    fn step(&mut self, py: Python<'_>, denoised: C64Array<'_>) -> PyResult<bool> {
        let x = c_slice("denoised", &denoised)?;
        let inner = &mut self.inner;
        py.detach(|| inner.step(x)).map_err(err)
    }

    /// The `(rows, items)` record so far.
    fn stats_into(&self, mut out: PyReadwriteArrayDyn<'_, f64>) -> PyResult<()> {
        fill(
            "stats",
            &self.inner.record(),
            c_slice_mut("stats", &mut out)?,
        )
    }

    /// The iterate; it completes the record.
    fn finish_into(
        &mut self,
        py: Python<'_>,
        mut out: PyReadwriteArrayDyn<'_, Complex<f32>>,
    ) -> PyResult<()> {
        let (inner, out) = (&mut self.inner, c_slice_mut("out", &mut out)?);
        py.detach(|| inner.finish_into(out)).map_err(err)
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SolverSteps>()
}
