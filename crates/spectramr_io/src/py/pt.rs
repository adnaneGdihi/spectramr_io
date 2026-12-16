//! Python shims of the `.pt` reader: a tensor (or one entry of a dict, list or tuple) read into a
//! fresh array or a caller's buffer, the entry listing read from the pickle alone, a whole payload
//! as numpy arrays and plain values, and one non-tensor entry. `write.rs` is the writer.

mod map;
mod write;

use super::core::pt_archive;
use super::core::pt_dict::{self, Out, OutKey};
use super::core::pt_list;
use super::core::pt_read::PtTensor;
use super::core::reader::Reader;
use super::read::{Record, fill_new, read_new, read_out, selector, to_py};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyList, PyString, PyTuple};
use std::path::{Path, PathBuf};

/// `(array, attrs)` of the tensor at `key` (a `/`-joined path; the root tensor when `None`).
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_pt<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<PtTensor>(py, &path, &self::selector(selector, key))
}

/// [`read_pt`] decoded straight into `out` (exact shape and dtype, C-contiguous, writeable).
#[pyfunction]
#[pyo3(signature = (path, key, out, selector=None))]
fn read_pt_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<PtTensor>(py, &path, &sel, out, PyValueError::new_err)
}

/// `[(path, torch_dtype, shape, strides), ...]` of every tensor, from the pickle only.
#[pyfunction]
fn list_pt(py: Python<'_>, path: PathBuf) -> PyResult<Bound<'_, PyList>> {
    // The tree is not `Send`; it is built, walked and dropped inside the detached section.
    let entries = py
        .detach(|| pt_list::entries(&pt_archive::open(&path)?.root))
        .map_err(|e| to_py("pt", e))?;
    let rows = entries
        .into_iter()
        .map(|e| {
            PyTuple::new(
                py,
                [
                    e.path.into_pyobject(py)?.into_any(),
                    e.torch_dtype.into_pyobject(py)?.into_any(),
                    PyTuple::new(py, e.shape)?.into_any(),
                    PyTuple::new(py, e.strides)?.into_any(),
                ],
            )
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, rows)
}

/// `out` as Python objects; each tensor is decoded into a fresh array with the GIL released.
pub(super) fn build<'py>(
    py: Python<'py>,
    out: Out,
    leaf: &dyn Fn(PtTensor) -> PyResult<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let all = |v: Vec<Out>| {
        v.into_iter()
            .map(|x| build(py, x, leaf))
            .collect::<PyResult<Vec<_>>>()
    };
    Ok(match out {
        Out::None => py.None().into_bound(py),
        Out::Bool(b) => PyBool::new(py, b).to_owned().into_any(),
        Out::Int(i) => i.into_pyobject(py)?.into_any(),
        Out::Float(f) => f.into_pyobject(py)?.into_any(),
        Out::Str(s) => PyString::new(py, &s).into_any(),
        Out::Bytes(b) => PyBytes::new(py, &b).into_any(),
        Out::Tuple(v) => PyTuple::new(py, all(v)?)?.into_any(),
        Out::List(v) => PyList::new(py, all(v)?)?.into_any(),
        Out::Dict(entries) => {
            let d = PyDict::new(py);
            for (k, v) in entries {
                let v = build(py, v, leaf)?;
                match k {
                    OutKey::Str(s) => d.set_item(s, v)?,
                    OutKey::Int(i) => d.set_item(i, v)?,
                }
            }
            d.into_any()
        }
        Out::Tensor(t) => leaf(t)?,
    })
}

/// The payload of the `.pt` file at `path` as nested Python values: dicts (an `OrderedDict` too),
/// lists, tuples, `str`, `int`, `float`, `bool`, `None` and `bytes`, and every tensor as a numpy
/// array (float16 and bfloat16 as raw `uint16` words, as `read_pt`; `list_pt` names the float).
/// With `keys`, only those top-level entries, in that order; the rest are not read.
#[pyfunction]
#[pyo3(signature = (path, keys=None))]
fn read_pt_dict<'py>(
    py: Python<'py>,
    path: PathBuf,
    keys: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyAny>> {
    let out = py
        .detach(|| pt_dict::read(&pt_archive::open(&path)?, keys.as_deref()))
        .map_err(|e| to_py("pt", pt_dict::at(&path, e)))?;
    build(py, out, &|t| {
        let layout = t.layout();
        let (array, ()) = fill_new(py, "pt", &layout, |buf| {
            t.bind(&path)
                .and_then(|t| t.read_into(buf))
                .map_err(|e| pt_dict::at(&path, e))
        })?;
        Ok(array)
    })
}

/// The top-level entry `key` of the `.pt` file at `path`, which must hold no tensor, as Python
/// values. No storage is opened: only the pickle is read.
#[pyfunction]
fn read_pt_meta<'py>(py: Python<'py>, path: PathBuf, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let out = py
        .detach(|| pt_dict::meta(&pt_archive::open(&path)?, key))
        .map_err(|e| to_py("pt", pt_dict::at(&path, e)))?;
    build(py, out, &|_| {
        Err(PyValueError::new_err("a meta entry holds no tensor"))
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_pt, m)?)?;
    m.add_function(wrap_pyfunction!(read_pt_into, m)?)?;
    m.add_function(wrap_pyfunction!(list_pt, m)?)?;
    m.add_function(wrap_pyfunction!(read_pt_dict, m)?)?;
    m.add_function(wrap_pyfunction!(read_pt_meta, m)?)?;
    map::register(m)?;
    write::register(m)
}
