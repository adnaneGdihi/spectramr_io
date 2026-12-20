//! The loader snapshot records of a traced item (`datasets::trace`) handed to Python: per record
//! `(name, {label: tensor or None}, {param: value})`, in the order the item path took them.
//! Tensors move out without a copy (`tensor::from_array`); parameters are plain Python values.

use super::super::datasets::trace::Record;
use super::super::sample::Entry as Slot;
use super::classes::meta_py::{As, meta_out};
use super::classes::tensor::from_array;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

fn tensor<'py>(py: Python<'py>, slot: Option<Slot<'static>>) -> PyResult<Bound<'py, PyAny>> {
    match slot {
        None => Ok(py.None().into_bound(py)),
        Some(Slot::Image(img)) => from_array(py, img.into_data()),
        Some(Slot::Array { data, .. }) => from_array(py, data),
        Some(Slot::Meta(m)) => meta_out(py, &m, As::Tensor),
    }
}

/// `records` as a list of `(name, tensors, params)` tuples.
pub fn records(py: Python<'_>, records: Vec<Record>) -> PyResult<Bound<'_, PyList>> {
    let out = PyList::empty(py);
    for r in records {
        let tensors = PyDict::new(py);
        for (label, slot) in r.tensors {
            tensors.set_item(label, tensor(py, slot)?)?;
        }
        let params = PyDict::new(py);
        for (name, value) in &r.params {
            params.set_item(name, meta_out(py, value, As::Python)?)?;
        }
        let name = r.name.into_pyobject(py)?.into_any();
        out.append(PyTuple::new(
            py,
            [name, tensors.into_any(), params.into_any()],
        )?)?;
    }
    Ok(out)
}
