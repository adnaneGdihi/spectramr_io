//! gzip encoding for the NIfTI writer: libdeflate members with a fixed header (MTIME 0, no name),
//! so one thread gives reproducible bytes. Writers write exactly the path given; publishing
//! atomically belongs to `shared.utils.safe_io.atomic_publish`.

use libdeflater::{CompressionLvl, Compressor};
use pyo3::buffer::PyUntypedBuffer;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes};
use rayon::prelude::*;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

/// Smallest block of a multi-member stream; smaller blocks cost ratio for no speed.
pub const MIN_BLOCK: usize = 1 << 20;

pub fn check_level(level: i64) -> Result<CompressionLvl, String> {
    if !(1..=12).contains(&level) {
        return Err(format!("level must be in 1..=12, got {level}"));
    }
    CompressionLvl::new(level as i32)
        .map_err(|e| format!("libdeflate rejected level {level}: {e:?}"))
}

fn member(lvl: CompressionLvl, data: &[u8]) -> Result<Vec<u8>, String> {
    let mut c = Compressor::new(lvl);
    let mut out = vec![0u8; c.gzip_compress_bound(data.len())];
    let n = c
        .gzip_compress(data, &mut out)
        .map_err(|e| format!("gzip compression failed: {e}"))?;
    out.truncate(n);
    Ok(out)
}

/// Block length for `threads`: the whole input for one thread, else >= MIN_BLOCK. The output
/// depends on `(data, level, threads)` only, never on the size of the rayon pool.
pub fn block_len(len: usize, threads: usize) -> usize {
    if threads <= 1 {
        len.max(1)
    } else {
        MIN_BLOCK.max(len.div_ceil(threads))
    }
}

/// One gzip member (`threads == 1`) or concatenated members compressed in parallel.
pub fn compress(data: &[u8], level: i64, threads: usize) -> Result<Vec<u8>, String> {
    let lvl = check_level(level)?;
    if threads == 0 {
        return Err("threads must be >= 1, got 0".into());
    }
    let block = block_len(data.len(), threads);
    if data.len() <= block {
        return member(lvl, data);
    }
    let parts: Vec<Vec<u8>> = data
        .par_chunks(block)
        .map(|chunk| member(lvl, chunk))
        .collect::<Result<_, _>>()?;
    Ok(parts.concat())
}

/// Create or truncate `path`, write `bytes` and fsync the file. Atomic publication is the
/// caller's job (`shared.utils.safe_io.atomic_publish` passes its temp path here).
pub fn write_file(path: &Path, bytes: &[u8]) -> io::Result<()> {
    let mut file = fs::File::create(path)?;
    file.write_all(bytes)?;
    file.sync_all()
}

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

fn threads_arg(obj: Option<&Bound<'_, PyAny>>) -> PyResult<usize> {
    let t = int_arg("threads", obj, 1)?;
    usize::try_from(t)
        .ok()
        .filter(|&t| t >= 1)
        .ok_or_else(|| PyValueError::new_err(format!("threads must be >= 1, got {t}")))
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

/// [`gzip_compress`], then write and fsync `path` (no temp, no rename).
#[pyfunction]
#[pyo3(signature = (path, data, level=None, threads=None))]
fn write_gzip(
    py: Python<'_>,
    path: PathBuf,
    data: &Bound<'_, PyAny>,
    level: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let out = compress_buffer(py, data, level, threads)?;
    py.detach(|| write_file(&path, &out))?;
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("GZIP_MIN_BLOCK", MIN_BLOCK)?;
    m.add_function(wrap_pyfunction!(gzip_compress, m)?)?;
    m.add_function(wrap_pyfunction!(write_gzip, m)?)?;
    Ok(())
}

#[cfg(test)]
#[path = "gzip_writer_tests.rs"]
mod tests;
