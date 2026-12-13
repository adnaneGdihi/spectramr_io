//! Python surface of the registered NEX average (`kernels/repetition/nex.rs`). The CPU entry takes
//! numpy repetitions; the CUDA entry (`nex_cuda.rs`) takes device pointers. `spectramr_io.nex`
//! picks by device and owns the files.

use super::plane::{dtype_name, err, threads_of};
use crate::kernels::math::Real;
use crate::kernels::repetition::nex::{Registration, average};
use crate::kernels::repetition::register::{SLICES, UPSAMPLE};
use num_complex::Complex;
use numpy::{Element, PyArray1, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// What the average measured, stamped by the caller into the file next to the backend.
pub(super) fn info<'py>(
    py: Python<'py>,
    shifts: &[(f64, f64)],
    window: (usize, usize),
    backend: &str,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("backend", backend)?;
    d.set_item("shifts", shifts.to_vec())?;
    d.set_item("window", window)?;
    Ok(d)
}

fn run<'py, T: Real>(
    py: Python<'py>,
    reps: &[Bound<'py, PyAny>],
    registration: Registration,
    threads: usize,
) -> PyResult<Bound<'py, PyDict>>
where
    Complex<T>: Element,
{
    let arrays = reps
        .iter()
        .map(|r| r.extract::<PyReadonlyArrayDyn<'_, Complex<T>>>())
        .collect::<PyResult<Vec<_>>>()?;
    let shape: [usize; 4] = arrays[0].shape().try_into().map_err(|_| {
        PyValueError::new_err(format!(
            "repetitions must be (S, C, H, W), got {:?}",
            arrays[0].shape()
        ))
    })?;
    if let Some(a) = arrays.iter().find(|a| a.shape() != shape) {
        return Err(PyValueError::new_err(format!(
            "repetitions must share one shape, got {shape:?} and {:?}",
            a.shape()
        )));
    }
    let views = arrays
        .iter()
        .map(|a| super::c_slice("repetition", a))
        .collect::<PyResult<Vec<_>>>()?;
    let got = py
        .detach(|| average(&views, shape, registration, threads))
        .map_err(err)?;
    let d = info(py, &got.shifts, got.window, "cpu")?;
    let k = PyArray1::from_vec(py, got.kspace).reshape(shape)?;
    d.set_item("kspace", k)?;
    Ok(d)
}

/// The registered phase-aligned mean of complex64 or complex128 repetitions `(S, C, H, W)` on the
/// host: a dict of `kspace` (the average), `shifts` (`[(dy, dx)]` against the first), `window`
/// and `backend`. `registration` is `"translation"` or `"none"`; anything else raises.
#[pyfunction]
#[pyo3(signature = (reps, registration="translation", threads=None))]
fn nex_average_cpu<'py>(
    py: Python<'py>,
    reps: Vec<Bound<'py, PyAny>>,
    registration: &str,
    threads: Option<usize>,
) -> PyResult<Bound<'py, PyDict>> {
    let reg = Registration::parse(registration).map_err(err)?;
    let t = threads_of(threads)?;
    let first = reps.first().ok_or_else(|| {
        PyValueError::new_err("[M4Raw] _average_reps received no repetitions to average.")
    })?;
    match dtype_name("repetition", first)?.as_str() {
        "complex64" => run::<f32>(py, &reps, reg, t),
        "complex128" => run::<f64>(py, &reps, reg, t),
        other => Err(PyTypeError::new_err(format!(
            "repetitions must be complex64 or complex128, got {other}"
        ))),
    }
}

/// `(slices, upsample)` of the shift estimator, recorded in every averaged file.
#[pyfunction]
fn nex_estimator() -> (usize, usize) {
    (SLICES, UPSAMPLE)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nex_average_cpu, m)?)?;
    m.add_function(wrap_pyfunction!(nex_estimator, m)?)?;
    #[cfg(feature = "cuda")]
    super::nex_cuda::register(m)?;
    Ok(())
}
