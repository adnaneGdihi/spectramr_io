//! Python values for the HDF5 reader: the element-type dispatch, a fallible array allocation,
//! attributes as h5py hands them back, and the record dict of `readers/hdf5.py`.

use super::hdf5::{self, Elem, Plan};
use hdf5_reader::{Attribute, Datatype, StringSize, VarLenKind};
use numpy::{Complex32, Complex64, PyArrayDyn, PyArrayMethods};
use pyo3::exceptions::{PyNotImplementedError, PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyString, PyTuple};

/// Binds `$T` to the Rust element type of `$elem` for the body.
macro_rules! with_elem {
    ($elem:expr, $T:ident => $body:expr) => {
        match $elem {
            Elem::Bool => {
                type $T = bool;
                $body
            }
            Elem::I8 => {
                type $T = i8;
                $body
            }
            Elem::U8 => {
                type $T = u8;
                $body
            }
            Elem::I16 => {
                type $T = i16;
                $body
            }
            Elem::U16 => {
                type $T = u16;
                $body
            }
            Elem::I32 => {
                type $T = i32;
                $body
            }
            Elem::U32 => {
                type $T = u32;
                $body
            }
            Elem::I64 => {
                type $T = i64;
                $body
            }
            Elem::U64 => {
                type $T = u64;
                $body
            }
            Elem::F32 => {
                type $T = f32;
                $body
            }
            Elem::F64 => {
                type $T = f64;
                $body
            }
            Elem::C64 => {
                type $T = Complex32;
                $body
            }
            Elem::C128 => {
                type $T = Complex64;
                $body
            }
        }
    };
}
pub(super) use with_elem;

/// `numpy.zeros`, which raises (ValueError, MemoryError) where `PyArray::new` would abort. Its
/// calloc'd pages fault in under pread at half the cost of `numpy.empty`'s reused heap pages
/// (whole 36 MiB volume: 24 against 43 ms, measured 2026-12-02), matching h5py.
pub(super) fn empty<'py, T: numpy::Element>(
    py: Python<'py>,
    shape: &[usize],
) -> PyResult<Bound<'py, PyArrayDyn<T>>> {
    let arr = py
        .import("numpy")?
        .getattr("zeros")?
        .call1((PyTuple::new(py, shape)?, numpy::dtype::<T>(py)))?;
    Ok(arr.cast_into::<PyArrayDyn<T>>()?)
}

pub(super) fn as_bytes<T>(s: &mut [T]) -> &mut [u8] {
    // SAFETY: every element type above is plain old data; the byte view covers the same memory.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().cast(), std::mem::size_of_val(s)) }
}

fn string_value<'py>(py: Python<'py>, a: &Attribute) -> PyResult<Bound<'py, PyAny>> {
    let fixed = matches!(
        a.datatype,
        Datatype::String {
            size: StringSize::Fixed(_),
            ..
        }
    );
    let err =
        |e: hdf5_reader::error::Error| PyValueError::new_err(format!("attribute {}: {e}", a.name));
    let one = |s: String| {
        if fixed {
            PyBytes::new(py, s.as_bytes()).into_any()
        } else {
            PyString::new(py, &s).into_any()
        }
    };
    if a.shape.is_empty() {
        return Ok(one(a.read_string().map_err(err)?));
    }
    Ok(PyList::new(py, a.read_strings().map_err(err)?.into_iter().map(one))?.into_any())
}

/// An attribute as h5py hands it back, with scalars as plain Python values.
fn attr_value<'py>(py: Python<'py>, a: &Attribute) -> PyResult<Bound<'py, PyAny>> {
    let is_string = matches!(a.datatype, Datatype::String { .. })
        || matches!(
            a.datatype,
            Datatype::VarLen {
                kind: VarLenKind::String,
                ..
            }
        );
    if is_string {
        return string_value(py, a);
    }
    let elem = hdf5::elem_of(&a.datatype).map_err(|e| {
        PyNotImplementedError::new_err(format!("native hdf5 reader: attribute {}: {e:?}", a.name))
    })?;
    let shape: Vec<usize> = a.shape.iter().map(|&n| n as usize).collect();
    let want = shape
        .iter()
        .try_fold(elem.size(), |acc, &n| acc.checked_mul(n))
        .ok_or_else(|| {
            PyOSError::new_err(format!("attribute {} has an impossible shape", a.name))
        })?;
    if a.raw_data.len() < want {
        return Err(PyOSError::new_err(format!(
            "attribute {} holds {} of {want} bytes",
            a.name,
            a.raw_data.len()
        )));
    }
    let arr = with_elem!(elem, T => {
        let arr = empty::<T>(py, &shape)?;
        as_bytes(unsafe { arr.as_slice_mut() }?).copy_from_slice(&a.raw_data[..want]);
        arr.into_any()
    });
    if a.shape.is_empty() {
        arr.call_method0("item")
    } else {
        Ok(arr)
    }
}

pub(super) fn record<'py>(
    py: Python<'py>,
    plan: &Plan,
    file_attrs: &[Attribute],
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    let attrs = |list: &[Attribute]| -> PyResult<Bound<'py, PyDict>> {
        let out = PyDict::new(py);
        for a in list {
            out.set_item(&a.name, attr_value(py, a)?)?;
        }
        Ok(out)
    };
    d.set_item("source_format", "hdf5")?;
    d.set_item("key", &plan.name)?;
    d.set_item("shape_on_disk", PyTuple::new(py, &plan.shape)?)?;
    d.set_item(
        "disk_dtype",
        with_elem!(plan.elem, T => numpy::dtype::<T>(py)),
    )?;
    d.set_item("affine", py.None())?;
    d.set_item("spacing", py.None())?;
    d.set_item("scl_slope", 1.0)?;
    d.set_item("scl_inter", 0.0)?;
    d.set_item("scaling_applied", false)?;
    d.set_item("h5_attrs", attrs(&plan.attrs)?)?;
    d.set_item("file_attrs", attrs(file_attrs)?)?;
    Ok(d)
}
