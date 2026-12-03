//! Lossless PNG encoding for snapshots (8/16-bit grey, RGB, RGBA); writes exactly the path given. Defaults and their size evidence: `tests/test_writers.py`.

use super::gzip_writer::write_file;
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use png::{BitDepth, ColorType, Compression, Filter};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::path::PathBuf;

pub enum Pixels<'a> {
    U8(&'a [u8]),
    U16(&'a [u16]),
}

pub fn compression(name: &str) -> Result<Compression, String> {
    match name {
        "fast" => Ok(Compression::Fast),
        "default" => Ok(Compression::Balanced),
        "best" => Ok(Compression::High),
        _ => Err(format!(
            "compression must be one of fast, default, best; got {name:?}"
        )),
    }
}

pub fn filter(name: &str) -> Result<Filter, String> {
    match name {
        "none" => Ok(Filter::NoFilter),
        "sub" => Ok(Filter::Sub),
        "adaptive" => Ok(Filter::Adaptive),
        _ => Err(format!(
            "filter must be one of none, sub, adaptive; got {name:?}"
        )),
    }
}

/// `(height, width, colour)` for (H, W), (H, W, 1), (H, W, 3) or (H, W, 4).
pub fn layout(shape: &[usize]) -> Result<(u32, u32, ColorType), String> {
    let (h, w, c) = match *shape {
        [h, w] => (h, w, 1),
        [h, w, c] => (h, w, c),
        _ => return Err(format!("array must be (H, W) or (H, W, C), got {shape:?}")),
    };
    let colour = match c {
        1 => ColorType::Grayscale,
        3 => ColorType::Rgb,
        4 => ColorType::Rgba,
        _ => return Err(format!("channels must be 1, 3 or 4, got {c}")),
    };
    let dim = |v: usize| u32::try_from(v).ok().filter(|&v| v > 0);
    match (dim(h), dim(w)) {
        (Some(h), Some(w)) => Ok((h, w, colour)),
        _ => Err(format!("image must be non-empty and fit u32, got {h}x{w}")),
    }
}

pub fn encode(
    px: Pixels<'_>,
    shape: &[usize],
    comp: Compression,
    filt: Filter,
) -> Result<Vec<u8>, String> {
    let (h, w, colour) = layout(shape)?;
    let mut out = Vec::new();
    let mut enc = png::Encoder::new(&mut out, w, h);
    enc.set_color(colour);
    enc.set_depth(match px {
        Pixels::U8(_) => BitDepth::Eight,
        Pixels::U16(_) => BitDepth::Sixteen,
    });
    enc.set_compression(comp);
    enc.set_filter(filt); // after: set_compression overwrites the filter
    let mut writer = enc.write_header().map_err(|e| e.to_string())?;
    match px {
        Pixels::U8(s) => writer.write_image_data(s),
        // PNG stores 16-bit samples big-endian.
        Pixels::U16(s) => {
            let be: Vec<u8> = s.iter().flat_map(|v| v.to_be_bytes()).collect();
            writer.write_image_data(&be)
        }
    }
    .map_err(|e| e.to_string())?;
    writer.finish().map_err(|e| e.to_string())?;
    Ok(out)
}

fn encode_array(
    py: Python<'_>,
    array: &Bound<'_, PyAny>,
    compression_name: &str,
    filter_name: &str,
) -> PyResult<Vec<u8>> {
    let comp = compression(compression_name).map_err(PyValueError::new_err)?;
    let filt = filter(filter_name).map_err(PyValueError::new_err)?;
    let not_contiguous = |_| PyValueError::new_err("array must be C-contiguous");
    if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, u8>>() {
        let s = a.as_slice().map_err(not_contiguous)?;
        let shape = a.shape().to_vec();
        py.detach(|| encode(Pixels::U8(s), &shape, comp, filt))
    } else if let Ok(a) = array.extract::<PyReadonlyArrayDyn<'_, u16>>() {
        let s = a.as_slice().map_err(not_contiguous)?;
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

/// [`png_encode`], then write and fsync `path` (no temp, no rename).
#[pyfunction]
#[pyo3(signature = (path, array, compression="fast", filter="adaptive"))]
fn write_png(
    py: Python<'_>,
    path: PathBuf,
    array: &Bound<'_, PyAny>,
    compression: &str,
    filter: &str,
) -> PyResult<()> {
    let out = encode_array(py, array, compression, filter)?;
    py.detach(|| write_file(&path, &out))?;
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(png_encode, m)?)?;
    m.add_function(wrap_pyfunction!(write_png, m)?)?;
    Ok(())
}

#[cfg(test)]
#[path = "png_writer_tests.rs"]
mod tests;
