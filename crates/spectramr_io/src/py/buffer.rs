//! The in-memory input shared by the readers that take a path or a buffer.

use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyMemoryView};

/// `src` as bytes when it is a buffer (`bytes`, `bytearray`, `memoryview`), else `None`.
pub(super) fn buffer_of<'py>(src: &Bound<'py, PyAny>) -> PyResult<Option<Bound<'py, PyBytes>>> {
    if let Ok(b) = src.cast::<PyBytes>() {
        return Ok(Some(b.clone()));
    }
    if src.is_instance_of::<PyByteArray>() || src.is_instance_of::<PyMemoryView>() {
        let bytes = src
            .py()
            .import("builtins")?
            .getattr("bytes")?
            .call1((src,))?;
        return Ok(Some(bytes.cast_into::<PyBytes>()?));
    }
    Ok(None)
}
