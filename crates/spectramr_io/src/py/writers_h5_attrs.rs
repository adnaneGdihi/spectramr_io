//! `write_h5`'s attribute and string-dataset values, owned for the write: h5py's `attrs[k] = v`
//! conversions and refusals, and `strings={name: str | bytes}`.

use super::core::dtype::DType;
use super::core::hdf5_ty::Ty;
use super::core::hdf5_writer::Attr;
use super::writers_files::borrow;
use super::writers_h5_payload::bytes_of;
use super::writers_h5_types::{is_typed, layout};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};

/// `strings={name: str | bytes | np.bytes_}`: scalar string datasets. `str` is a variable-length
/// UTF-8 value and `bytes` a variable-length ASCII one; `np.bytes_` is h5py's fixed-length `S{n}`,
/// returned as a 0-d array for the typed path.
#[allow(clippy::type_complexity)]
pub(super) fn string_values<'py>(
    py: Python<'py>,
    strings: Option<&Bound<'py, PyDict>>,
) -> PyResult<(
    Vec<(String, Vec<u8>, bool)>,
    Vec<(String, Bound<'py, PyAny>)>,
)> {
    let (mut out, mut fixed) = (Vec::new(), Vec::new());
    for (k, v) in strings.into_iter().flat_map(|d| d.iter()) {
        let k: String = k.extract()?;
        if let Ok(s) = v.cast_exact::<PyString>() {
            out.push((k, s.to_str()?.as_bytes().to_vec(), true));
        } else if let Ok(b) = v.cast_exact::<PyBytes>() {
            out.push((k, b.as_bytes().to_vec(), false));
        } else if v.is_instance_of::<PyBytes>() {
            fixed.push((k, py.import("numpy")?.getattr("asarray")?.call1((v,))?));
        } else {
            return Err(PyTypeError::new_err(format!(
                "string dataset {k}: str, bytes or numpy.bytes_, not {}",
                v.get_type().name()?
            )));
        }
    }
    Ok((out, fixed))
}

/// An attribute value owned for the write: text bytes or a numeric array's C-order bytes.
pub(super) enum AttrValue {
    Text(String, Vec<u8>, bool),
    Texts(String, Vec<Vec<u8>>),
    Data(String, DType, bool, Vec<usize>, Vec<u8>),
    /// `np.bytes_` and `S` arrays (fixed-length strings), structured arrays.
    Raw(String, Ty, Vec<usize>, Vec<u8>),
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
            AttrValue::Raw(k, ty, shape, bytes) => (k, Attr::Raw { ty, shape, bytes }),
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
        if is_typed(&a.getattr("dtype")?)? && kind != "O" {
            let (ty, shape, bytes) = raw_attr(py, &k, &a)?;
            out.push(AttrValue::Raw(k, ty, shape, bytes));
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
            "M" | "m" => {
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

/// An attribute of a fixed-size non-numeric type (`np.bytes_`, `S` arrays, structured arrays):
/// its type, shape and C-order bytes.
pub(super) fn raw_attr(
    py: Python<'_>,
    name: &str,
    a: &Bound<'_, PyAny>,
) -> PyResult<(Ty, Vec<usize>, Vec<u8>)> {
    let l = layout(py, &a.getattr("dtype")?)?;
    if !l.objects.is_empty() {
        return Err(PyTypeError::new_err(format!(
            "attribute {name}: variable-length members are not written natively"
        )));
    }
    let shape: Vec<usize> = a.getattr("shape")?.extract()?;
    let c = py
        .import("numpy")?
        .call_method1("ascontiguousarray", (a,))?;
    Ok((l.ty, shape, bytes_of(&c)?))
}
