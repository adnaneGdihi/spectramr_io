//! The in-memory input shared by the readers that take a path or a buffer. Only the DICOM readers
//! take a `Source`; the NIfTI reader uses `buffer_of` directly.

use super::core::dicom_source::Source;
use pyo3::exceptions::PyTypeError;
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

/// `src` as a DICOM source (a buffer's bytes or a path); anything else is a `TypeError` naming its type.
pub(super) fn src_of(src: &Bound<'_, PyAny>) -> PyResult<Source> {
    if let Some(buf) = buffer_of(src)? {
        return Ok(Source::Bytes(buf.as_bytes().into()));
    }
    src.extract().map(Source::Path).map_err(|_| {
        let ty = src.get_type();
        let name = ty.name().map_or_else(|_| "?".into(), |n| n.to_string());
        PyTypeError::new_err(format!(
            "src must be a path or a bytes-like buffer, not {name}"
        ))
    })
}
