//! One refusal of every variant, raised through the binding's one mapper (`plane::err`), so a test
//! reads the exception class each arrives as against the class `core::refusal` documents for it.

use super::super::core::refusal::samples;
use super::plane::err;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;

/// `(variant, documented exception class name)` of every sample.
#[pyfunction]
fn refusal_samples() -> Vec<(String, String)> {
    let all = samples();
    all.into_iter()
        .map(|(v, r)| (v, r.class().exception().to_owned()))
        .collect()
}

/// Raises sample `variant` as the binding raises a refusal.
#[pyfunction]
fn refuse_sample(variant: &str) -> PyResult<()> {
    match samples().into_iter().find(|(v, _)| v == variant) {
        Some((_, r)) => Err(err(r.into())),
        None => Err(PyKeyError::new_err(format!("no sample {variant:?}"))),
    }
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(refusal_samples, m)?)?;
    m.add_function(wrap_pyfunction!(refuse_sample, m)?)
}
