//! Python shims of the readers other than NIfTI and DICOM: each converts its arguments and hands the
//! core `Reader` to the shared mechanism in `read.rs`.

use super::buffer::src_of;
use super::core::dicom_source::Source;
use super::core::hdf5;
use super::core::hdf5_source::Hdf5Source;
use super::core::jpeg_read::Jpeg;
use super::core::npy::{Npy, NpyText};
use super::core::png_luma::PngLuma;
use super::core::png_read::Png;
use super::core::reader::Reader;
use super::read::{Record, read_new, read_out, record, selector, to_py};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, record)`: the selection of `dataset` (the file's only dataset when `None`).
#[pyfunction]
#[pyo3(signature = (path, dataset=None, selector=None))]
fn read_hdf5<'py>(
    py: Python<'py>,
    path: PathBuf,
    dataset: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Hdf5Source>(py, &path, &self::selector(selector, dataset))
}

/// Reads the selection into `out` (C-contiguous, writeable, exact shape and dtype); returns the record.
#[pyfunction]
#[pyo3(signature = (path, dataset, out, selector=None))]
fn read_hdf5_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    dataset: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, dataset);
    read_out::<Hdf5Source>(py, &path, &sel, out)
}

/// Hints the kernel to fetch the stored bytes of a selection (`posix_fadvise(WILLNEED)`), for a
/// read that comes later; returns the bytes hinted. Moves no data and changes no value.
#[pyfunction]
#[pyo3(signature = (path, dataset=None, selector=None))]
fn advise_hdf5(
    py: Python<'_>,
    path: PathBuf,
    dataset: Option<&str>,
    selector: Option<&Bound<'_, PyAny>>,
) -> PyResult<u64> {
    let sel = self::selector(selector, dataset);
    py.detach(|| super::core::advise::advise_hdf5(&path, &sel))
        .map_err(|e| to_py("hdf5", e))
}

/// [`advise_hdf5`] for any file: the whole file is hinted.
#[pyfunction]
fn advise_file(py: Python<'_>, path: PathBuf) -> PyResult<u64> {
    py.detach(|| super::core::advise::advise_file(&path))
        .map_err(|e| to_py("file", e))
}

/// Closes every cached handle of this process.
#[pyfunction]
fn hdf5_close_all() {
    hdf5::close_all();
}

/// Number of HDF5 files this process holds open.
#[pyfunction]
fn hdf5_open_files() -> usize {
    hdf5::open_count()
}

/// `(array, attrs)` of a `.npy`, or of array `key` of a `.npz` (its only array when `None`);
/// native-endian, in the file's C or Fortran order. Object arrays and exotic dtypes raise; text
/// comes back as numpy's `<U` or `|S`.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_npy<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    let sel = self::selector(selector, key);
    let src = py
        .detach(|| NpyText::open(&path, &sel))
        .map_err(|e| to_py(NpyText::FORMAT, e))?;
    let text = src.text();
    let (array, attrs) = record(py, src)?;
    let Some((dtype, fortran)) = text else {
        return Ok((array, attrs));
    };
    // The code units are the axis next in memory; the view makes it one element long.
    let turned = |a: Bound<'py, PyAny>| if fortran { a.getattr("T") } else { Ok(a) };
    let array = turned(array)?.call_method1("view", (dtype,))?;
    let array = turned(array.get_item((py.Ellipsis(), 0))?)?;
    Ok((array, attrs))
}

/// [`read_npy`] straight into `out` (exact shape and dtype, the file's memory order).
#[pyfunction]
#[pyo3(signature = (path, key, out, selector=None))]
fn read_npy_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<Npy>(py, &path, &sel, out)
}

/// `(array, attrs)` of a PNG. `mode=None`: as stored, `(H, W)` or `(H, W, C)` uint8/uint16,
/// palettes expanded. `mode="L"`: Pillow's `convert("L")`, `(H, W)` uint8, for every kind
/// (`core/png_luma.rs`). Any other mode raises.
#[pyfunction]
#[pyo3(signature = (path, selector=None, mode=None))]
fn read_png<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
    mode: Option<&str>,
) -> PyResult<Record<'py>> {
    let sel = self::selector(selector, None);
    if luma_of("read_png", mode)? {
        read_new::<PngLuma>(py, &path, &sel)
    } else {
        read_new::<Png>(py, &path, &sel)
    }
}

/// Whether `mode` asks for Pillow's `convert("L")`; `None` is as stored, anything else raises.
fn luma_of(func: &str, mode: Option<&str>) -> PyResult<bool> {
    match mode {
        None => Ok(false),
        Some("L") => Ok(true),
        Some(m) => Err(PyValueError::new_err(format!(
            "{func} mode is None or 'L'; got {m:?}"
        ))),
    }
}

/// `(array, attrs)` of a JPEG file or in-memory JPEG (`bytes`, `bytearray`, `memoryview`).
/// `mode=None`: uint8 `(H, W)` grey or `(H, W, 3)` RGB as stored. `mode="L"`: Pillow's `convert("L")`.
/// Not bitwise Pillow's: see `core/jpeg_read.rs`. CMYK, arithmetic-coded and more than 8-bit files raise.
#[pyfunction]
#[pyo3(signature = (src, selector=None, mode=None))]
fn read_jpeg<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
    mode: Option<&str>,
) -> PyResult<Record<'py>> {
    let luma = luma_of("read_jpeg", mode)?;
    let sel = self::selector(selector, None);
    let jpeg = match src_of(src)? {
        Source::Bytes(data) => py.detach(|| Jpeg::open_bytes(&data, &sel, luma)),
        Source::Path(path) => py.detach(|| Jpeg::open_file(&path, &sel, luma)),
    };
    record(py, jpeg.map_err(|e| to_py("jpeg", e))?)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_hdf5, m)?)?;
    m.add_function(wrap_pyfunction!(read_hdf5_into, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_close_all, m)?)?;
    m.add_function(wrap_pyfunction!(advise_hdf5, m)?)?;
    m.add_function(wrap_pyfunction!(advise_file, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_open_files, m)?)?;
    m.add_function(wrap_pyfunction!(read_npy, m)?)?;
    m.add_function(wrap_pyfunction!(read_npy_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_png, m)?)?;
    m.add_function(wrap_pyfunction!(read_jpeg, m)?)?;
    m.add("HDF5_MAX_OPEN_FILES", hdf5::max_open())
}
