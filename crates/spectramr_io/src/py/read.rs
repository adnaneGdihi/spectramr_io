//! The one binding mechanism of every reader: the Python index to a core `Selector`, the core
//! `Error` to its Python exception, `Attrs` to a dict, and a `Reader` driven into a fresh
//! numpy array or a caller's array with the GIL released for open and decode.

use super::alloc::{as_bytes, empty, with_dtype, zeros};
use super::core::dtype::DType;
use super::core::error::Error;
use super::core::hdf5_list::fixed_bytes;
use super::core::reader::{Attr, Attrs, Layout, Order, Reader};
use super::core::select::{Ax, Form, Selector};
use super::core::uninit;
use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyNotImplementedError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyEllipsis, PyList, PySlice, PyString, PyTuple};
use std::mem::MaybeUninit;
use std::path::Path;

/// `(array, attrs)`, what every `read_*` returns.
pub type Record<'py> = (Bound<'py, PyAny>, Bound<'py, PyDict>);

fn repr(o: &Bound<'_, PyAny>) -> String {
    o.repr().map_or_else(|_| "?".into(), |r| r.to_string())
}

fn ax(item: &Bound<'_, PyAny>) -> Ax {
    if item.is(PyEllipsis::get(item.py())) {
        return Ax::Ellipsis;
    }
    if item.is_instance_of::<PyBool>() {
        return Ax::Bad(repr(item));
    }
    if let Ok(s) = item.cast::<PySlice>() {
        let part = |n: &str| s.getattr(n)?.extract::<Option<i64>>();
        return match (part("start"), part("stop"), part("step")) {
            (Ok(a), Ok(b), Ok(c)) => Ax::Slice(a, b, c),
            _ => Ax::Bad(repr(item)),
        };
    }
    item.extract::<i64>()
        .map_or_else(|_| Ax::Bad(repr(item)), Ax::Int)
}

/// The caller's index as a `Selector`. Never raises: a malformed entry stays `Ax::Bad`, and
/// each format rejects it with its own exception.
pub fn selector(obj: Option<&Bound<'_, PyAny>>, key: Option<&str>) -> Selector {
    let key = key.map(str::to_owned);
    let Some(o) = obj.filter(|o| !o.is_none()) else {
        return Selector {
            key,
            ..Selector::all()
        };
    };
    let (items, form) = match o.cast::<PyTuple>() {
        Ok(t) => (t.iter().map(|i| ax(&i)).collect(), Form::Tuple),
        Err(_) => (vec![ax(o)], Form::Bare),
    };
    Selector {
        items,
        form,
        repr: repr(o),
        key,
    }
}

/// `plane::err`, with the reader named on a refused feature.
pub fn to_py(format: &str, e: Error) -> PyErr {
    match e {
        Error::Unsupported(m) => {
            PyNotImplementedError::new_err(format!("native {format} reader: {m}"))
        }
        e => super::plane::err(e),
    }
}

fn array<'py>(
    py: Python<'py>,
    dt: DType,
    shape: &[usize],
    bytes: &[u8],
) -> PyResult<Bound<'py, PyAny>> {
    with_dtype!(dt, T => {
        let a = zeros::<T>(py, shape, false)?;
        // SAFETY: a fresh array no other reference sees; `bytes` are elements of `T`, so the copy
        // leaves every byte of the array valid.
        unsafe { as_bytes(a.as_slice_mut()?) }.copy_from_slice(bytes);
        Ok(a.into_any())
    })
}

pub fn attr<'py>(py: Python<'py>, a: &Attr) -> PyResult<Bound<'py, PyAny>> {
    let all = |v: &[Attr]| v.iter().map(|x| attr(py, x)).collect::<PyResult<Vec<_>>>();
    Ok(match a {
        Attr::None => py.None().into_bound(py),
        Attr::Bool(b) => PyBool::new(py, *b).to_owned().into_any(),
        Attr::Int(i) => i.into_pyobject(py)?.into_any(),
        Attr::Float(f) => f.into_pyobject(py)?.into_any(),
        Attr::Str(s) => PyString::new(py, s).into_any(),
        Attr::Bytes(b) => PyBytes::new(py, b).into_any(),
        Attr::Dtype(s) => py.import("numpy")?.getattr("dtype")?.call1((s,))?,
        Attr::Tuple(v) => PyTuple::new(py, all(v)?)?.into_any(),
        Attr::List(v) => PyList::new(py, all(v)?)?.into_any(),
        Attr::Array(dt, shape, bytes) => array(py, *dt, shape, bytes)?,
        Attr::Scalar(dt, bytes) => array(py, *dt, &[], bytes)?.call_method0("item")?,
        Attr::Dict(d) => dict(py, d)?.into_any(),
        // A list, as before arrays existed; `hdf5_attrs(arrays=True)` returns h5py's array.
        Attr::Strs {
            text,
            padding,
            items,
            ..
        } => {
            let one = |b: &Vec<u8>| match padding {
                Some(p) => str_item(py, *text, &fixed_bytes(b, p)),
                None => str_item(py, *text, b),
            };
            PyList::new(py, items.iter().map(one).collect::<PyResult<Vec<_>>>()?)?.into_any()
        }
    })
}

fn str_item<'py>(py: Python<'py>, text: bool, b: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    match text {
        true => Ok(PyString::new(
            py,
            std::str::from_utf8(b).map_err(|e| PyValueError::new_err(e.to_string()))?,
        )
        .into_any()),
        false => Ok(PyBytes::new(py, b).into_any()),
    }
}

/// `numpy.array(items, dtype=S{width} | object).reshape(shape)`, as h5py builds a string array.
pub(super) fn str_array<'py>(
    py: Python<'py>,
    shape: &[usize],
    width: Option<usize>,
    text: bool,
    items: &[Vec<u8>],
) -> PyResult<Bound<'py, PyAny>> {
    let list = PyList::new(
        py,
        items
            .iter()
            .map(|b| str_item(py, text, b))
            .collect::<PyResult<Vec<_>>>()?,
    )?;
    let dtype = width.map_or_else(|| "O".to_string(), |n| format!("S{n}"));
    py.import("numpy")?
        .call_method1("array", (list, dtype))?
        .call_method1("reshape", (PyTuple::new(py, shape)?,))
}

pub fn dict<'py>(py: Python<'py>, attrs: &Attrs) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in attrs {
        d.set_item(k, attr(py, v)?)?;
    }
    Ok(d)
}

/// A bool array must hold 0 or 1 in every byte; a file byte of 2 is not a `bool`.
fn ensure_bool(dtype: DType, bytes: &[u8]) -> Result<(), Error> {
    if dtype == DType::Bool && bytes.iter().any(|&b| b > 1) {
        return Err(Error::Value(
            "bool array holds a byte other than 0 or 1".into(),
        ));
    }
    Ok(())
}

/// A fresh zero-filled array of `layout`, written by `fill` with the GIL released.
pub fn fill_new<'py, Out: Send>(
    py: Python<'py>,
    format: &str,
    layout: &Layout,
    fill: impl FnOnce(&mut [u8]) -> Result<Out, Error> + Send,
) -> PyResult<(Bound<'py, PyAny>, Out)> {
    with_dtype!(layout.dtype, T => {
        let a = zeros::<T>(py, &layout.shape, layout.order == Order::F)?;
        let out = {
            let mut rw = a.try_readwrite().map_err(|e| PyValueError::new_err(e.to_string()))?;
            let s = rw.as_slice_mut().map_err(|e| PyValueError::new_err(e.to_string()))?;
            // SAFETY: the Reader contract: `fill` writes only valid elements of `T`.
            let bytes = unsafe { as_bytes(s) };
            let out = py.detach(|| fill(&mut *bytes)).map_err(|e| to_py(format, e))?;
            ensure_bool(layout.dtype, bytes).map_err(|e| to_py(format, e))?;
            out
        };
        Ok((a.into_any(), out))
    })
}

/// [`fill_new`] over a `numpy.empty` array: `fill` must write every byte, and the array is
/// returned only when it does.
pub fn fill_new_uninit<'py, Out: Send>(
    py: Python<'py>,
    format: &str,
    layout: &Layout,
    fill: impl FnOnce(&mut [MaybeUninit<u8>]) -> Result<Out, Error> + Send,
) -> PyResult<(Bound<'py, PyAny>, Out)> {
    with_dtype!(layout.dtype, T => {
        let a = empty::<T>(py, &layout.shape, layout.order == Order::F)?;
        // SAFETY: `a` is a fresh contiguous numpy.empty array no other reference sees, so its data
        // pointer covers `len` elements of `T`. The view is built from the raw pointer, never as a
        // `&mut [T]`, because the elements (bool, floats) are not yet valid values.
        let bytes = unsafe {
            std::slice::from_raw_parts_mut(
                a.data().cast::<MaybeUninit<u8>>(),
                a.len() * std::mem::size_of::<T>(),
            )
        };
        let out = py.detach(|| fill(&mut *bytes)).map_err(|e| to_py(format, e))?;
        // SAFETY: `fill` returned Ok, so it wrote every byte (the Reader contract).
        ensure_bool(layout.dtype, unsafe { uninit::assume_init(bytes) }).map_err(|e| to_py(format, e))?;
        Ok((a.into_any(), out))
    })
}

/// `(array, attrs)` of an opened source: the array and the attrs come from one GIL release,
/// since TWIX takes its channel ids from the same reads as the samples.
pub fn record<'py, R: Reader>(py: Python<'py>, src: R) -> PyResult<Record<'py>> {
    let (array, attrs) = if R::WRITES_EVERY_BYTE {
        fill_new_uninit(py, R::FORMAT, &src.layout(), |out| {
            src.read_with_attrs_uninit(out)
        })?
    } else {
        fill_new(py, R::FORMAT, &src.layout(), |out| src.read_with_attrs(out))?
    };
    Ok((array, dict(py, &attrs)?))
}

pub fn read_new<'py, R: Reader>(
    py: Python<'py>,
    path: &Path,
    sel: &Selector,
) -> PyResult<Record<'py>> {
    let src = py
        .detach(|| R::open(path, sel))
        .map_err(|e| to_py(R::FORMAT, e))?;
    record(py, src)
}

/// Decode into `out`, which must have the selection's shape, dtype and memory order and be
/// writeable; returns the attrs. `dtype_err` is the exception a wrong dtype raises.
pub fn read_out<'py, R: Reader>(
    py: Python<'py>,
    path: &Path,
    sel: &Selector,
    out: &Bound<'py, PyAny>,
    dtype_err: fn(String) -> PyErr,
) -> PyResult<Bound<'py, PyDict>> {
    let src = py
        .detach(|| R::open(path, sel))
        .map_err(|e| to_py(R::FORMAT, e))?;
    read_src_out(py, src, out, dtype_err)
}

/// [`read_out`] for a source the caller already opened (a reader with options beyond a `Selector`).
pub fn read_src_out<'py, R: Reader>(
    py: Python<'py>,
    src: R,
    out: &Bound<'py, PyAny>,
    dtype_err: fn(String) -> PyErr,
) -> PyResult<Bound<'py, PyDict>> {
    let lay = src.layout();
    let order = if lay.order == Order::F {
        "Fortran"
    } else {
        "C"
    };
    let want = format!(
        "out must be a writeable {order}-contiguous {} array of shape {:?}",
        lay.dtype.name(),
        lay.shape
    );
    let bad = |got: String| PyValueError::new_err(format!("{want}; got {got}"));
    with_dtype!(lay.dtype, T => {
        let a = out.cast::<PyArrayDyn<T>>().map_err(|_| {
            let got = out.getattr("dtype").map_or_else(|_| repr(out), |d| d.to_string());
            dtype_err(format!("{want}; got dtype {got}"))
        })?;
        if a.shape() != lay.shape.as_slice() {
            return Err(bad(format!("shape {:?}", a.shape())));
        }
        let contiguous = match lay.order {
            Order::C => a.is_c_contiguous(),
            Order::F => a.is_fortran_contiguous(),
        };
        if !contiguous {
            return Err(bad("a non-contiguous array".into()));
        }
        let mut rw = a.try_readwrite().map_err(|e| bad(e.to_string()))?;
        // SAFETY: the Reader contract: `read_with_attrs` writes only valid elements of `T`.
        let bytes = unsafe { as_bytes(rw.as_slice_mut().map_err(|e| bad(e.to_string()))?) };
        let attrs = py
            .detach(|| src.read_with_attrs(&mut *bytes))
            .map_err(|e| to_py(R::FORMAT, e))?;
        ensure_bool(lay.dtype, bytes).map_err(|e| to_py(R::FORMAT, e))?;
        dict(py, &attrs)
    })
}
