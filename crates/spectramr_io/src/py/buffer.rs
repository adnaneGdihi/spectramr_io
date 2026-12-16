//! The in-memory input shared by the readers that take a path or a buffer.

use super::core::dicom_source::Source;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyByteArray, PyBytes, PyMemoryView};
use std::path::PathBuf;
use std::sync::Arc;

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

/// A `src` argument: the bytes of a buffer, or a path.
pub(super) enum Src {
    Bytes(Arc<[u8]>),
    Path(PathBuf),
}

/// `src` as a buffer's bytes or a path; anything else is a `TypeError` naming its type.
pub(super) fn src_of(src: &Bound<'_, PyAny>) -> PyResult<Src> {
    if let Some(buf) = buffer_of(src)? {
        return Ok(Src::Bytes(buf.as_bytes().into()));
    }
    src.extract().map(Src::Path).map_err(|_| {
        let ty = src.get_type();
        let name = ty.name().map_or_else(|_| "?".into(), |n| n.to_string());
        PyTypeError::new_err(format!(
            "src must be a path or a bytes-like buffer, not {name}"
        ))
    })
}

impl From<Src> for Source {
    fn from(s: Src) -> Self {
        match s {
            Src::Bytes(b) => Source::Bytes(b),
            Src::Path(p) => Source::Path(p),
        }
    }
}
