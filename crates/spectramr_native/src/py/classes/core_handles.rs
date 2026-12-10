//! The core handles a stage option can carry as a resource: the Python object a shell holds
//! (`_native_cache`, `_native_core`, `_native_mask`) as the shared Rust value its core built.
//! Peak memory: one `Arc` clone.

#[cfg(feature = "parity")]
use super::super::super::transforms::project::espirit_stage::MapCache;
#[cfg(feature = "parity")]
use super::super::super::transforms::project::loader_mask::LoaderMask;
#[cfg(feature = "parity")]
use super::super::super::transforms::project::mrf_spiral::SpiralWindows;
#[cfg(feature = "parity")]
use super::super::super::transforms::project::non_cartesian::Acquisitions;
use super::espirit_py::EspiritCacheCore;
use super::loader_mask_py::LoaderMaskCore;
use super::non_cartesian_py::{MrfSpiralCore, NonCartesianCore};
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
    if let Ok(c) = v.extract::<PyRef<'_, NonCartesianCore>>() {
        return Ok(Some(c.inner.clone() as Handle));
    }
    if let Ok(c) = v.extract::<PyRef<'_, LoaderMaskCore>>() {
        return Ok(Some(c.inner.clone() as Handle));
    }
    let name = v.get_type().name()?;
    Err(PyTypeError::new_err(format!(
        "option {k}: a {name} is no core handle"
    )))
}

/// A type name and the test that a handle holds a value of that type.
#[cfg(feature = "parity")]
type Probe = (&'static str, fn(&Handle) -> bool);

/// The Rust value a handle holds, by type name, for each type `handle_of` can return.
#[cfg(feature = "parity")]
fn held(h: &Handle) -> Option<&'static str> {
    let kinds: [Probe; 4] = [
        ("MapCache", |h| h.is::<MapCache>()),
        ("SpiralWindows", |h| h.is::<SpiralWindows>()),
        ("Acquisitions", |h| h.is::<Acquisitions>()),
        ("LoaderMask", |h| h.is::<LoaderMask>()),
    ];
    kinds.iter().find(|(_, is)| is(h)).map(|(n, _)| *n)
}

/// `plane_core_kind(obj)`: the Rust value `handle_of` takes from `obj` (None for a disabled
/// cache), refused as a stage option named `core` would be. A probe of the resource conversion.
#[pyfunction]
#[cfg(feature = "parity")]
fn plane_core_kind(v: &Bound<'_, PyAny>) -> PyResult<Option<&'static str>> {
    let Some(h) = handle_of("core", v)? else {
        return Ok(None);
    };
    held(&h)
        .map(Some)
        .ok_or_else(|| PyTypeError::new_err("option core: the handle holds no known core value"))
}

#[cfg(feature = "parity")]
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_core_kind, m)?)
}
