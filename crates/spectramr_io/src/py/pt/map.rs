//! `map_pt` and `map_pt_dict`: the tensors of a `.pt` file as read-only numpy views of the mapped
//! file (`torch.load(mmap=True)`), host-side and zero-copy. The array's base is a `PtMapping`
//! that owns the mapping, so the file stays mapped while any view lives.

use super::build;
use crate::core::pt_archive;
use crate::core::pt_dict;
use crate::core::pt_list;
use crate::core::pt_mmap::{Mapping, View};
use crate::core::pt_read::PtTensor;
use crate::core::reader::Reader;
use crate::py::alloc::with_dtype;
use crate::py::read::{Record, dict, to_py};
use numpy::PyArray;
use numpy::ndarray::{ArrayView, IxDyn, ShapeBuilder};
use pyo3::prelude::*;
use std::path::PathBuf;
use std::sync::Arc;

/// Owns a file mapping; the base object of every array that views it.
#[pyclass(frozen, module = "spectramr_io", name = "PtMapping")]
struct PtMapping {
    _map: Arc<Mapping>,
}

/// `view` as a read-only array whose base is `owner`.
fn array<'py>(py: Python<'py>, owner: &Py<PtMapping>, v: &View) -> PyResult<Bound<'py, PyAny>> {
    with_dtype!(v.dtype, T => {
        // SAFETY: `View` checked every extent and the alignment of `T`; the mapping outlives the
        // array because `owner` (holding it) becomes the array's base object.
        let view = unsafe {
            ArrayView::from_shape_ptr(
                IxDyn(&v.shape).strides(IxDyn(&v.strides)),
                v.ptr().cast::<T>(),
            )
        };
        let a = unsafe { PyArray::borrow_from_array(&view, owner.bind(py).clone().into_any()) };
        a.call_method1("setflags", (false,))?;
        Ok(a.into_any())
    })
}

/// `(array, attrs)` of the tensor at `key` (the root tensor when `None`), mapped, not read.
#[pyfunction]
#[pyo3(signature = (path, key=None))]
fn map_pt<'py>(py: Python<'py>, path: PathBuf, key: Option<&str>) -> PyResult<Record<'py>> {
    let (attrs, map, t) = py
        .detach(|| {
            let archive = pt_archive::open(&path)?;
            let key = key.unwrap_or_default().to_owned();
            let t = pt_list::resolve(&archive.root, &key)?;
            let t = PtTensor::plan(&archive, &t, key, &[])?;
            Ok((t.attrs()?, Mapping::open(&path)?, t))
        })
        .map_err(|e| to_py("pt", pt_dict::at(&path, e)))?;
    let v = t
        .view(&map, &path)
        .map_err(|e| to_py("pt", pt_dict::at(&path, e)))?;
    let owner = Py::new(py, PtMapping { _map: map })?;
    Ok((array(py, &owner, &v)?, dict(py, &attrs)?))
}

/// [`read_pt_dict`](super) with every tensor a mapped view; the file is mapped once.
#[pyfunction]
#[pyo3(signature = (path, keys=None))]
fn map_pt_dict<'py>(
    py: Python<'py>,
    path: PathBuf,
    keys: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyAny>> {
    let fail = |e| to_py("pt", pt_dict::at(&path, e));
    let (out, map) = py
        .detach(|| {
            let out = pt_dict::read(&pt_archive::open(&path)?, keys.as_deref())?;
            Ok((out, Mapping::open(&path)?))
        })
        .map_err(fail)?;
    let owner = Py::new(
        py,
        PtMapping {
            _map: Arc::clone(&map),
        },
    )?;
    build(py, out, &|t| {
        let v = t.view(&map, &path).map_err(fail)?;
        array(py, &owner, &v)
    })
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PtMapping>()?;
    m.add_function(wrap_pyfunction!(map_pt, m)?)?;
    m.add_function(wrap_pyfunction!(map_pt_dict, m)?)?;
    Ok(())
}
