//! The core handles a stage option can carry as a resource: the Python object a shell holds
//! (`_native_cache`, `_native_core`) as the shared Rust value its core built.
//! Peak memory: one `Arc` clone.

use super::espirit_py::EspiritCacheCore;
use super::non_cartesian_py::MrfSpiralCore;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use std::any::Any;
use std::sync::Arc;

type Handle = Arc<dyn Any + Send + Sync>;

/// The handle `v` holds; None when the core has no value (a disabled cache). An object that is
/// no known core is refused by the option's name.
pub fn handle_of(k: &str, v: &Bound<'_, PyAny>) -> PyResult<Option<Handle>> {
    if let Ok(c) = v.extract::<PyRef<'_, EspiritCacheCore>>() {
        return Ok(c.cache.clone().map(|c| c as Handle));
    }
    if let Ok(c) = v.extract::<PyRef<'_, MrfSpiralCore>>() {
        return Ok(Some(c.inner.clone() as Handle));
    }
    let name = v.get_type().name()?;
    Err(PyTypeError::new_err(format!(
        "option {k}: a {name} is no core handle"
    )))
}
