//! Argument helpers shared by the select/conv/resample bindings: dtype dispatch, the aliasing
//! check of `*_into` outputs, and the optional thread count of a call.

use super::super::core::scoped_par;
use numpy::{PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;

/// The dtype of a numpy array as its `str` (`"float32"`, `"int16"`, ...).
pub fn dtype_name(name: &str, a: &Bound<'_, PyAny>) -> PyResult<String> {
    let arr = a
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))?;
    arr.dtype().getattr("name")?.extract::<String>()
}

/// The shape of a numpy array.
pub fn shape_of(a: &Bound<'_, PyAny>) -> PyResult<Vec<usize>> {
    Ok(a.cast::<PyUntypedArray>()?.shape().to_vec())
}

/// Refuse an output that shares memory with an input.
pub fn no_alias(py: Python<'_>, x: &Bound<'_, PyAny>, out: &Bound<'_, PyAny>) -> PyResult<()> {
    let shares = py
        .import("numpy")?
        .getattr("may_share_memory")?
        .call1((x, out))?;
    if shares.is_truthy()? {
        return Err(PyValueError::new_err("out must not overlap the input"));
    }
    Ok(())
}

/// The thread count of one call: `threads`, else the library's (`set_num_threads`, `RAYON_NUM_THREADS`).
pub fn threads_of(threads: Option<usize>) -> PyResult<usize> {
    match threads {
        Some(0) => Err(PyValueError::new_err("threads must be positive")),
        Some(n) => Ok(n),
        None => scoped_par::threads().map_err(|e| PyValueError::new_err(e.0)),
    }
}

/// Run `$body` with `$t` bound to the Rust type of numpy dtype string `$d`, over the listed types.
macro_rules! dispatch {
    ($d:expr, $what:expr, |$t:ident| $body:expr, [$($ty:ty => $n:literal),* $(,)?]) => {{
        match $d.as_str() {
            $($n => { type $t = $ty; $body })*
            other => Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{} does not accept dtype {other}", $what
            ))),
        }
    }};
}
pub(super) use dispatch;
