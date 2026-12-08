//! Thread pool and CPU-feature introspection, so profiles can stamp what actually ran and the
//! native thread count can be fixed to share cores with torch/MKL instead of oversubscribing them.

use super::core::scoped_par::{current, env_threads, set_threads};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

pyo3::create_exception!(
    spectramr_native,
    NativeMklUnavailable,
    PyRuntimeError,
    "The `mkl` build cannot open Intel MKL or pin its settings; no kernel falls back."
);

/// `{"feature": False}` in the default build; with `mkl`, the library, its version, the layers
/// and the CBWR branch read back from MKL (opening it now, so a missing one raises
/// `NativeMklUnavailable`).
#[pyfunction]
fn mkl_provenance(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("feature", cfg!(feature = "mkl"))?;
    #[cfg(feature = "mkl")]
    for (k, v) in super::super::kernels::mkl::provenance().map_err(super::plane::err)? {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// Fix the thread count of every native parallel call (0: `RAYON_NUM_THREADS`, else all cores),
/// sharing cores with torch/MKL. Only before the first parallel call: a later call raises instead
/// of silently keeping the old size, and so does a `RAYON_NUM_THREADS` that is not a count.
#[pyfunction]
fn set_num_threads(n: usize) -> PyResult<()> {
    if n == 0 {
        env_threads().map_err(|e| PyValueError::new_err(e.0))?;
    }
    set_threads(n).map_err(PyRuntimeError::new_err)
}

/// Threads a native parallel call uses.
#[pyfunction]
fn num_threads() -> PyResult<usize> {
    current().map_err(|e| PyValueError::new_err(e.0))
}

/// Instruction sets the kernels can dispatch to on this CPU, widest first.
#[pyfunction]
fn cpu_features() -> Vec<&'static str> {
    let mut f = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512vl") {
            f.push("avx512f+avx512vl");
        }
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            f.push("avx2+fma");
        }
    }
    f.push("baseline");
    f
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(num_threads, m)?)?;
    m.add_function(wrap_pyfunction!(cpu_features, m)?)?;
    m.add_function(wrap_pyfunction!(mkl_provenance, m)?)?;
    m.add(
        "NativeMklUnavailable",
        m.py().get_type::<NativeMklUnavailable>(),
    )?;
    Ok(())
}
