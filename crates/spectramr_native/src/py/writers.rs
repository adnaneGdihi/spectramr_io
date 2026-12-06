//! Python surface of the writers: argument checks, buffer borrowing and the GIL release around
//! the core encoders (`core/gzip_writer.rs`, `core/png_writer.rs`). A file is written in place
//! unless `atomic=True` publishes it through `core/publish.rs`; the owner's `WriterService`
//! passes its own temp path and renames it, so it leaves `atomic` off.

use super::core::gzip_writer::{MAX_THREADS, MIN_BLOCK, check_level, check_threads, compress};
use super::core::png_writer::{Pixels, compression, encode, filter};
use super::core::publish::{Sink, put, write_to};
use super::plane::err;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes};
use std::path::PathBuf;

/// An integer argument (`default` when omitted) that refuses `bool`, which would read as 0 or 1.
pub fn int_arg(name: &str, obj: Option<&Bound<'_, PyAny>>, default: i64) -> PyResult<i64> {
    let Some(obj) = obj else {
        return Ok(default);
    };
    if obj.is_instance_of::<PyBool>() {
        return Err(PyValueError::new_err(format!(
            "{name} must be an int, not bool"
        )));
    }
    obj.extract::<i64>()
}

/// The one `threads` parser of the writers: an int in `1..=MAX_THREADS` (default 1).
pub(super) fn threads_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let t = int_arg("threads", obj, 1)?;
    let bad = || PyValueError::new_err(format!("threads must be in 1..={MAX_THREADS}, got {t}"));
    let t = usize::try_from(t).map_err(|_| bad())?;
    check_threads(t).map_err(|_| bad())
}

/// The bytes of a C-contiguous buffer, borrowed for as long as `buf` holds the export.
fn bytes_of(buf: &PyUntypedBuffer) -> PyResult<&[u8]> {
    if !buf.is_c_contiguous() {
        return Err(PyValueError::new_err("data must be a C-contiguous buffer"));
    }
    let n = buf.len_bytes();
    if n == 0 {
        return Ok(&[]);
    }
    // SAFETY: the exporter keeps `n` readable bytes alive until `buf` is released.
    Ok(unsafe { std::slice::from_raw_parts(buf.buf_ptr() as *const u8, n) })
}

fn compress_buffer(
    py: Python<'_>,
    data: &Bound<'_, PyAny>,
    level: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
) -> PyResult<Vec<u8>> {
    let (level, threads) = (int_arg("level", level, 6)?, threads_arg(threads)?);
    check_level(level).map_err(PyValueError::new_err)?;
    let buf = PyUntypedBuffer::get(data)?;
    let src = bytes_of(&buf)?;
    py.detach(|| compress(src, level, threads))
        .map_err(PyValueError::new_err)
}

/// gzip-compress any C-contiguous buffer (no input copy) at `level` 1..=12 (default 6) on
/// `threads` (default 1); the GIL is released while compressing.
#[pyfunction]
#[pyo3(signature = (data, level=None, threads=None))]
fn gzip_compress<'py>(
    py: Python<'py>,
    data: &Bound<'py, PyAny>,
    level: Option<&Bound<'py, PyAny>>,
    threads: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = compress_buffer(py, data, level, threads)?;
    Ok(PyBytes::new(py, &out))
}

/// [`gzip_compress`] into `path` (fsynced; `atomic`: published through a temp sibling).
#[pyfunction]
#[pyo3(signature = (path, data, level=None, threads=None, *, atomic=false))]
fn write_gzip(
    py: Python<'_>,
    path: PathBuf,
    data: &Bound<'_, PyAny>,
    level: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    atomic: bool,
) -> PyResult<()> {
    let out = compress_buffer(py, data, level, threads)?;
    py.detach(|| write_to(&path, Sink::atomic(atomic), |f| put(f, &out, "file")))
        .map_err(err)
}

fn register_gzip(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("GZIP_MIN_BLOCK", MIN_BLOCK)?;
    m.add("GZIP_MAX_THREADS", MAX_THREADS)?;
    m.add_function(wrap_pyfunction!(gzip_compress, m)?)?;
    m.add_function(wrap_pyfunction!(write_gzip, m)?)?;
    Ok(())
}

fn encode_array(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    compression_name: &str,
    filter_name: &str,
) -> PyResult<Vec<u8>> {
    let comp = compression(compression_name).map_err(PyValueError::new_err)?;
    let filt = filter(filter_name).map_err(PyValueError::new_err)?;
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, u8>>() {
        let s = super::c_slice("array", &a)?;
        let shape = a.shape().to_vec();
        py.detach(|| encode(Pixels::U8(s), &shape, comp, filt))
    } else if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, u16>>() {
        let s = super::c_slice("array", &a)?;
        let shape = a.shape().to_vec();
        py.detach(|| encode(Pixels::U16(s), &shape, comp, filt))
    } else {
        return Err(PyTypeError::new_err(
            "array must be a numpy uint8 or uint16 array",
        ));
    }
    .map_err(PyValueError::new_err)
}

/// PNG bytes of a uint8/uint16 array; the GIL is released while encoding.
#[pyfunction]
#[pyo3(signature = (array, compression="fast", filter="adaptive"))]
fn png_encode<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    compression: &str,
    filter: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = encode_array(py, array, compression, filter)?;
    Ok(PyBytes::new(py, &out))
}

/// [`png_encode`] into `path` (fsynced; `atomic`: published through a temp sibling).
#[pyfunction]
#[pyo3(signature = (path, array, compression="fast", filter="adaptive", *, atomic=false))]
fn write_png(
    py: Python<'_>,
    path: PathBuf,
    array: &Bound<'_, PyAny>,
    compression: &str,
    filter: &str,
    atomic: bool,
) -> PyResult<()> {
    let out = encode_array(py, array, compression, filter)?;
    py.detach(|| write_to(&path, Sink::atomic(atomic), |f| put(f, &out, "file")))
        .map_err(err)
}

fn register_png(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(png_encode, m)?)?;
    m.add_function(wrap_pyfunction!(write_png, m)?)?;
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    register_gzip(m)?;
    register_png(m)
}
