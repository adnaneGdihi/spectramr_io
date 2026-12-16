//! Python surface of the registered NEX average (`kernels/repetition/nex.rs`). The CPU entry takes
//! numpy repetitions; the CUDA entry (`nex_cuda.rs`) takes device pointers. `spectramr_io.nex`
//! picks by device and owns the files.

use super::plane::{dtype_name, err, threads_of};
use crate::kernels::math::Real;
use crate::kernels::repetition::combine::{Combine, Mode};
use crate::kernels::repetition::nex::{Registration, average_with};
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
    window: Option<(usize, usize)>,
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
    (registration, spec, threads): (Registration, &Combine<'_>, usize),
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
        .detach(|| average_with(&views, shape, registration, spec, threads))
        .map_err(err)?;
    let d = info(py, &got.shifts, got.window, "cpu")?;
    let k = PyArray1::from_vec(py, got.kspace).reshape(shape)?;
    d.set_item("kspace", k)?;
    Ok(d)
}

/// `m4raw_dataset._average_reps` over complex64 or complex128 repetitions `(S, C, H, W)` on the
/// host: a dict of `kspace` (the combination), `shifts` (`[(dy, dx)]` against the first, or the
/// supplied ones), `window` (`None` for supplied shifts) and `backend`. `registration` is
/// `"translation"` or `"none"`; `mode` one of `complex_mean`, `phase_aligned_mean`, `rep_pair`.
/// `shifts` replace the estimate and need `registration="none"`. Anything else raises.
#[pyfunction]
#[pyo3(signature = (
    reps, registration="translation", threads=None, shifts=None, exclude_index=None,
    mode="phase_aligned_mean", pair_position=0
))]
#[allow(clippy::too_many_arguments)]
fn nex_average_cpu<'py>(
    py: Python<'py>,
    reps: Vec<Bound<'py, PyAny>>,
    registration: &str,
    threads: Option<usize>,
    shifts: Option<Vec<(f64, f64)>>,
    exclude_index: Option<usize>,
    mode: &str,
    pair_position: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let reg = Registration::parse(registration).map_err(err)?;
    let t = threads_of(threads)?;
    let spec = Combine {
        mode: Mode::parse(mode).map_err(err)?,
        exclude: exclude_index,
        pair_position,
        shifts: shifts.as_deref(),
    };
    let first = reps.first().ok_or_else(|| {
        PyValueError::new_err("[M4Raw] _average_reps received no repetitions to average.")
    })?;
    match dtype_name("repetition", first)?.as_str() {
        "complex64" => run::<f32>(py, &reps, (reg, &spec, t)),
        "complex128" => run::<f64>(py, &reps, (reg, &spec, t)),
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
