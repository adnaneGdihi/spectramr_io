//! Python shims of the `.pt` reader: a tensor (or one entry of a dict, list or tuple) read into a
//! fresh array or a caller's buffer, and the entry listing read from the pickle alone.

use super::core::pt_archive;
use super::core::pt_list;
use super::core::pt_read::PtTensor;
use super::read::{Record, read_new, read_out, selector, to_py};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use std::path::PathBuf;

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

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_pt, m)?)?;
    m.add_function(wrap_pyfunction!(read_pt_into, m)?)?;
    m.add_function(wrap_pyfunction!(list_pt, m)?)
}
