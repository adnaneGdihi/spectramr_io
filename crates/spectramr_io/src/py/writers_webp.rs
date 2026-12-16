//! Python surface of the WebP writer and the Pillow-compatible thumbnail (`core/webp_writer.rs`,
//! `core/pil_resize.rs`): the array is borrowed and the GIL is released while encoding.

use super::core::pil_resize::thumbnail;
use super::core::publish::{publish, put};
use super::core::webp_writer::{Mode, encode, layout, mode};
use super::plane::err;
use numpy::{PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::path::PathBuf;

type Layout = (usize, usize, usize);

fn pixels<'a>(a: &'a PyReadonlyArrayDyn<'_, u8>) -> PyResult<(&'a [u8], Layout)> {
    let lay = layout(a.shape()).map_err(PyValueError::new_err)?;
    Ok((super::c_slice("array", a)?, lay))
}

fn encode_array(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    (lossless, quality, method): (bool, Option<f64>, Option<i64>),
) -> PyResult<Vec<u8>> {
    let mode: Mode = mode(lossless, quality, method).map_err(PyValueError::new_err)?;
    let a = array
        .extract::<PyReadonlyArrayDyn<'_, u8>>()
        .map_err(|_| PyTypeError::new_err("array must be a numpy uint8 array"))?;
    let (px, lay) = pixels(&a)?;
    py.detach(|| encode(px, lay, mode))
        .map_err(PyValueError::new_err)
}

/// WebP bytes of a uint8 (H, W), (H, W, 1|3|4) array; lossy at `quality` (default 80) and `method`
/// (default 4), or pixel-exact with `lossless=True`.
#[pyfunction]
#[pyo3(signature = (array, lossless=false, quality=None, method=None))]
fn webp_encode<'py>(
    py: Python<'py>,
    array: &Bound<'py, PyAny>,
    lossless: bool,
    quality: Option<f64>,
    method: Option<i64>,
) -> PyResult<Bound<'py, PyBytes>> {
    let out = encode_array(py, array, (lossless, quality, method))?;
    Ok(PyBytes::new(py, &out))
}

/// [`webp_encode`] into `path`, published through a fsynced temp sibling.
#[pyfunction]
#[pyo3(signature = (path, array, lossless=false, quality=None, method=None))]
fn write_webp(
    py: Python<'_>,
    path: PathBuf,
    array: &Bound<'_, PyAny>,
    lossless: bool,
    quality: Option<f64>,
    method: Option<i64>,
) -> PyResult<()> {
    let out = encode_array(py, array, (lossless, quality, method))?;
    py.detach(|| publish(&path, |f| put(f, &out, "file")))
        .map_err(err)
}

/// Pillow's `Image.thumbnail((max_width, max_height))` of a uint8 (H, W), (H, W, 1|3|4) array;
/// a 4-channel array is RGBA. An image that already fits comes back as a copy.
#[pyfunction]
#[pyo3(signature = (array, max_width, max_height))]
fn thumbnail_u8<'py>(
    py: Python<'py>,
    array: PyReadonlyArrayDyn<'py, u8>,
    max_width: usize,
    max_height: usize,
) -> PyResult<Bound<'py, PyArrayDyn<u8>>> {
    if max_width == 0 || max_height == 0 {
        return Err(PyValueError::new_err("thumbnail sizes must be positive"));
    }
    let (px, lay) = pixels(&array)?;
    let (out, w, h) = py.detach(|| thumbnail(px, lay, (max_width, max_height)));
    let shape = match array.ndim() {
        2 => vec![h, w],
        _ => vec![h, w, lay.2],
    };
    numpy::PyArray1::from_vec(py, out).reshape(shape)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(webp_encode, m)?)?;
    m.add_function(wrap_pyfunction!(write_webp, m)?)?;
    m.add_function(wrap_pyfunction!(thumbnail_u8, m)?)?;
    Ok(())
}
