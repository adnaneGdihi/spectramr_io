//! Parity references of host stage math the device ports are compared against where the host
//! stage itself cannot be reached from a Python subject (a Python image is always image domain,
//! and `AcquiredNoisePower` reads k-space-domain images only).

use super::super::transforms::project::noise_power::power;
use num_complex::Complex;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;

/// `AcquiredNoisePower`'s value of one complex k-space `(C, H, W, 1)` (complex64 or complex128).
#[pyfunction]
fn noise_power_ref(x: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(a) = x.extract::<PyReadonlyArrayDyn<'_, Complex<f32>>>() {
        let sh = a.shape().to_vec();
        let v = super::c_slice("x", &a)?;
        return Ok(power(v, sh[0], sh[1] * sh[2]));
    }
    if let Ok(a) = x.extract::<PyReadonlyArrayDyn<'_, Complex<f64>>>() {
        let sh = a.shape().to_vec();
        let v = super::c_slice("x", &a)?;
        return Ok(power(v, sh[0], sh[1] * sh[2]));
    }
    Err(PyTypeError::new_err(
        "x must be complex64 or complex128 (C, H, W, 1)",
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(noise_power_ref, m)?)
}
