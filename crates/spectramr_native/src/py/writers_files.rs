//! Python surface of the file encoders (`core/npy_writer.rs`, `core/nifti_writer.rs`): a numpy
//! array of any strides is borrowed as a `strided::View` (never copied here), the GIL is released
//! for the encode, and every file is published atomically (`core/publish.rs`).

use super::core::dtype::DType;
use super::core::gzip_writer::Members;
use super::core::nifti_writer::{self, Recipe, Spec};
use super::core::npy_writer;
use super::core::npz_writer::{self, Member};
use super::core::publish::{publish, write_err};
use super::core::strided::View;
use super::plane::{affine_of, err};
use super::writers::int_arg;
use numpy::{PyArrayDescrMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::io::Write;
use std::path::PathBuf;

/// A borrowed numpy array: its bytes, element type and byte order.
pub struct Borrowed<'a> {
    pub view: View<'a>,
    pub dtype: DType,
    pub big: bool,
}

fn dtype_of(kind: u8, size: usize) -> Option<DType> {
    use DType::*;
    Some(match (kind, size) {
        (b'b', 1) => Bool,
        (b'i', 1) => I8,
        (b'u', 1) => U8,
        (b'i', 2) => I16,
        (b'u', 2) => U16,
        (b'i', 4) => I32,
        (b'u', 4) => U32,
        (b'i', 8) => I64,
        (b'u', 8) => U64,
        (b'f', 2) => F16,
        (b'f', 4) => F32,
        (b'f', 8) => F64,
        (b'c', 8) => C64,
        (b'c', 16) => C128,
        _ => return None,
    })
}

/// Borrow `obj` (a numpy array) without copying; the caller keeps `obj` alive.
pub fn borrow<'a>(name: &str, obj: &'a Bound<'_, PyAny>) -> PyResult<Borrowed<'a>> {
    let a = obj
        .cast::<PyUntypedArray>()
        .map_err(|_| PyTypeError::new_err(format!("{name} must be a numpy array")))?;
    let descr = a.dtype();
    let item = descr.itemsize();
    let dtype = dtype_of(descr.kind(), item).ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{name} has dtype {descr}; the writers take bool and numeric dtypes only"
        ))
    })?;
    let big = descr.is_native_byteorder() == Some(false);
    let (shape, strides) = (a.shape().to_vec(), a.strides().to_vec());
    let (mut lo, mut hi) = (0isize, 0isize);
    let empty = shape.contains(&0);
    if !empty {
        for (&n, &s) in shape.iter().zip(&strides) {
            let far = (n as isize - 1) * s;
            lo += far.min(0);
            hi += far.max(0);
        }
    }
    let span = if empty { 0 } else { (hi - lo) as usize + item };
    // SAFETY: numpy guarantees every element of a live array lies in `[data + lo, data + hi +
    // item)`; `obj` outlives `'a`, and the bytes are only read.
    let bytes = unsafe {
        let data = (*a.as_array_ptr()).fields.data as *const u8;
        if span == 0 {
            &[][..]
        } else {
            std::slice::from_raw_parts(data.offset(lo), span)
        }
    };
    let view = View::new(bytes, (-lo) as usize, shape, strides, item).map_err(err)?;
    Ok(Borrowed { view, dtype, big })
}

fn gzip_of(level: Option<&Bound<'_, PyAny>>) -> PyResult<Option<i64>> {
    match level {
        Some(l) if !l.is_none() => Ok(Some(int_arg("gzip_level", Some(l), 1)?)),
        _ => Ok(None),
    }
}

/// `out`, gzipped as fixed members when `level` is set.
fn encoded(
    out: &mut impl Write,
    level: Option<i64>,
    threads: usize,
    body: impl FnOnce(&mut dyn Write) -> super::core::error::Result<()>,
) -> super::core::error::Result<()> {
    match level {
        None => body(out),
        Some(l) => {
            let mut gz = Members::new(out, l, threads).map_err(super::core::error::Error::Value)?;
            body(&mut gz)?;
            gz.finish().map(drop).map_err(write_err("gzip members"))
        }
    }
}

/// `numpy.save(path, array)`, published atomically; the bytes are numpy's.
#[pyfunction]
fn write_npy(py: Python<'_>, path: PathBuf, array: &Bound<'_, PyAny>) -> PyResult<()> {
    let b = borrow("array", array)?;
    py.detach(|| publish(&path, |out| npy_writer::write(out, &b.view, b.dtype, b.big)))
        .map_err(err)
}

/// `nib.save(Nifti1Image(array, affine))` (`recipe="image"`) or `encodings.write_nifti`'s header
/// (`recipe="scanner"`, `vector` for C > 1), published atomically; `.nii.gz` when `gzip_level`.
#[pyfunction]
#[pyo3(signature = (path, array, affine, *, zooms=None, units=None, recipe="image", vector=false, gzip_level=None, threads=1))]
#[allow(clippy::too_many_arguments)]
fn write_nifti(
    py: Python<'_>,
    path: PathBuf,
    array: &Bound<'_, PyAny>,
    affine: PyReadonlyArray2<'_, f64>,
    zooms: Option<Vec<f64>>,
    units: Option<String>,
    recipe: &str,
    vector: bool,
    gzip_level: Option<&Bound<'_, PyAny>>,
    threads: usize,
) -> PyResult<()> {
    let b = borrow("array", array)?;
    let affine = affine_of(&affine)?;
    let recipe = match recipe {
        "image" => Recipe::Image,
        "scanner" => Recipe::Scanner { vector },
        r => {
            return Err(PyValueError::new_err(format!(
                "recipe {r:?} is not image or scanner"
            )));
        }
    };
    let level = gzip_of(gzip_level)?;
    let shape = b.view.shape().to_vec();
    let spec = Spec {
        dtype: b.dtype,
        shape: &shape,
        affine: &affine,
        zooms: zooms.as_deref(),
        units: units.as_deref(),
        recipe,
    };
    nifti_writer::header(&spec).map_err(err)?;
    py.detach(|| {
        publish(&path, |out| {
            encoded(out, level, threads, |mut w| {
                nifti_writer::write(&mut w, &b.view, b.big, &spec)
            })
        })
    })
    .map_err(err)
}

/// `numpy.savez_compressed(path, **arrays)` (`compressed=False`: `numpy.savez`), published
/// atomically; members in the dict's order.
#[pyfunction]
#[pyo3(signature = (path, arrays, compressed=true))]
fn write_npz(
    py: Python<'_>,
    path: PathBuf,
    arrays: &Bound<'_, PyDict>,
    compressed: bool,
) -> PyResult<()> {
    let items: Vec<(String, Bound<'_, PyAny>)> = arrays
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v)))
        .collect::<PyResult<_>>()?;
    let borrowed = items
        .iter()
        .map(|(k, v)| borrow(k, v))
        .collect::<PyResult<Vec<_>>>()?;
    let members: Vec<Member> = items
        .iter()
        .zip(&borrowed)
        .map(|((k, _), b)| Member {
            key: k,
            view: &b.view,
            dtype: b.dtype,
            big: b.big,
        })
        .collect();
    py.detach(|| publish(&path, |out| npz_writer::write(out, &members, compressed)))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_npz, m)?)?;
    m.add_function(wrap_pyfunction!(write_npy, m)?)?;
    m.add_function(wrap_pyfunction!(write_nifti, m)?)?;
    Ok(())
}
