//! `write_h5`'s attribute and string-dataset values, owned for the write: h5py's `attrs[k] = v`
//! conversions and refusals, and `strings={name: str | bytes}`.

use super::core::dtype::DType;
use super::core::hdf5_writer::Attr;
use super::plane::err;
use super::writers_files::borrow;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};

/// `strings={name: str | bytes}`: scalar variable-length string datasets, UTF-8 for `str`.
pub(super) fn string_values(
    strings: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<(String, Vec<u8>, bool)>> {
    let mut out = Vec::new();
    for (k, v) in strings.into_iter().flat_map(|d| d.iter()) {
        let k: String = k.extract()?;
        if let Ok(s) = v.cast_exact::<PyString>() {
            out.push((k, s.to_str()?.as_bytes().to_vec(), true));
        } else if let Ok(b) = v.cast::<PyBytes>() {
            out.push((k, b.as_bytes().to_vec(), false));
        } else {
            return Err(PyTypeError::new_err(format!(
                "string dataset {k}: str or bytes, not {}",
                v.get_type().name()?
            )));
        }
    }
    Ok(out)
}

/// An attribute value owned for the write: text bytes or a numeric array's C-order bytes.
pub(super) enum AttrValue {
    Text(String, Vec<u8>, bool),
    Texts(String, Vec<Vec<u8>>),
    Data(String, DType, bool, Vec<usize>, Vec<u8>),
}

impl AttrValue {
    pub(super) fn attr(&self) -> (&str, Attr<'_>) {
        match self {
            AttrValue::Text(k, v, utf8) => (
                k,
                Attr::Text {
                    value: v,
                    utf8: *utf8,
                },
            ),
            AttrValue::Texts(k, v) => (
                k,
                Attr::Texts {
                    values: v,
                    utf8: true,
                },
            ),
            AttrValue::Data(k, dtype, big, shape, bytes) => (
                k,
                Attr::Data {
                    dtype: *dtype,
                    big: *big,
                    shape,
                    bytes,
                },
            ),
        }
    }
}

/// h5py's `attrs[k] = v`: `str` as UTF-8 and `bytes` as ASCII variable-length strings, anything
/// else through `numpy.asarray` as a numeric scalar or array; h5py's refusals for the rest.
pub(super) fn attr_values(
    py: Python<'_>,
    attrs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<AttrValue>> {
    let asarray = py.import("numpy")?.getattr("asarray")?;
    let mut out = Vec::new();
    for (k, v) in attrs.into_iter().flat_map(|a| a.iter()) {
        let k: String = k.extract()?;
        if let Ok(s) = v.cast_exact::<PyString>() {
            out.push(AttrValue::Text(k, s.to_str()?.as_bytes().to_vec(), true));
            continue;
        }
        if let Ok(b) = v.cast_exact::<PyBytes>() {
            out.push(AttrValue::Text(k, b.as_bytes().to_vec(), false));
            continue;
        }
        let a = asarray.call1((v,))?;
        let kind: String = a.getattr("dtype")?.getattr("kind")?.extract()?;
        let ndim: usize = a.getattr("ndim")?.extract()?;
        if kind == "U" && ndim == 1 {
            // h5py stores a list of str as a 1-D variable-length UTF-8 string attribute.
            let items: Vec<String> = a.call_method0("tolist")?.extract()?;
            out.push(AttrValue::Texts(
                k,
                items.into_iter().map(String::into_bytes).collect(),
            ));
            continue;
        }
        let dt = a.getattr("dtype")?.repr()?;
        match kind.as_str() {
            "O" => {
                return Err(PyTypeError::new_err(format!(
                    "Object dtype {dt} has no native HDF5 equivalent"
                )));
            }
            "U" => {
                return Err(PyTypeError::new_err(format!(
                    "No conversion path for dtype: {dt}"
                )));
            }
            "S" | "V" | "M" | "m" => {
                return Err(PyTypeError::new_err(format!(
                    "attribute {k}: {dt} values are not written natively"
                )));
            }
            _ => {}
        }
        let b = borrow(&k, &a)?;
        if b.big && b.view.item() > 1 {
            // h5py writes it, but the native reader refuses a file carrying one.
            return Err(PyValueError::new_err(format!(
                "attribute {k} is big-endian; the native HDF5 reader reads little-endian attributes only"
            )));
        }
        let mut bytes = vec![0u8; b.view.len() * b.view.item()];
        b.view.gather(0, &mut bytes);
        out.push(AttrValue::Data(
            k,
            b.dtype,
            b.big,
            b.view.shape().to_vec(),
            bytes,
        ));
    }
    Ok(out)
}
