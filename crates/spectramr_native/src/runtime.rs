//! Thread pool and CPU-feature introspection, so profiles can stamp what actually ran and the
//! rayon pool can be sized to share cores with torch/MKL instead of oversubscribing them.

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

/// Size the global rayon pool. Only the first call can succeed; a second raises instead of
/// silently keeping the old size.
#[pyfunction]
fn set_num_threads(n: usize) -> PyResult<()> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(n)
        .build_global()
        .map_err(|e| PyRuntimeError::new_err(format!("rayon pool already initialised: {e}")))
}

#[pyfunction]
fn num_threads() -> usize {
    rayon::current_num_threads()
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
    Ok(())
}
