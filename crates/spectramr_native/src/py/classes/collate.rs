//! The loader's collate: torchio's batch layout from a list of subjects, one walk for both paths.
//!
//! Per key of the first subject, in its order: a tensor field is stacked (`plane_stack`), a numpy
//! field stacked and returned as numpy, a dict (an image) walked key by key, numbers become one
//! `torch.tensor`, anything else a list. When the items come from the stages (`Lifted`), an
//! image's `data` and `affine` are the stages' arrays, stacked into one new tensor with the GIL
//! released, and the subject supplies only the other keys (deep-copied, as the item copy the
//! Python path makes). Peak memory: the batch.

use super::super::super::core::error::Error;
use super::super::super::sample::subject::Subject;
use super::super::math::{StackError, stack_bytes};
use super::super::plane::{err, threads_of};
use super::image::ImageCore;
use super::loader::plane_stack;
use super::tensor::{alloc, torch};
use numpy::{PyArrayMethods, PyUntypedArray};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList};

/// `_stack`: the batch value of one field across the samples.
pub fn stack_values<'py>(
    py: Python<'py>,
    values: Vec<Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let first = &values[0];
    if first.is_instance(&torch(py)?.getattr("Tensor")?)? {
        return plane_stack(values);
    }
    if first.cast::<PyUntypedArray>().is_ok() {
        let np = py.import("numpy")?;
        let from = torch(py)?.getattr("from_numpy")?;
        let ts = values
            .iter()
            .map(|a| from.call1((np.call_method1("ascontiguousarray", (a,))?,)))
            .collect::<PyResult<Vec<_>>>()?;
        return plane_stack(ts)?.call_method0("numpy");
    }
    if first.is_instance_of::<PyDict>() {
        let out = PyDict::new(py);
        for key in first.cast::<PyDict>()?.keys() {
            let column = values
                .iter()
                .map(|v| v.get_item(&key))
                .collect::<PyResult<Vec<_>>>()?;
            out.set_item(&key, stack_values(py, column)?)?;
        }
        return Ok(out.into_any());
    }
    let list = PyList::new(py, &values)?;
    if first.is_instance_of::<PyInt>()
        || first.is_instance_of::<PyFloat>()
        || first.is_instance_of::<PyBool>()
    {
        return torch(py)?.call_method1("tensor", (list,));
    }
    Ok(list.into_any())
}

/// The images' arrays of `key` stacked into one new tensor (torch.stack's checks and messages).
fn stacked_data<'py>(
    py: Python<'py>,
    items: &[&Subject<'static>],
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let arrays = items
        .iter()
        .map(|s| s.image(key).map(|i| i.data()))
        .collect::<Result<Vec<_>, Error>>()
        .map_err(err)?;
    let dt = arrays[0].dtype();
    if let Some(k) = arrays.iter().position(|a| a.dtype() != dt) {
        return Err(PyRuntimeError::new_err(format!(
            "stack expects each tensor to have the same dtype, but got torch.{} at entry 0 and \
             torch.{} at entry {k}",
            dt.name(),
            arrays[k].dtype().name()
        )));
    }
    let shapes: Vec<Vec<usize>> = arrays.iter().map(|a| a.shape().to_vec()).collect();
    let mut shape = vec![arrays.len()];
    shape.extend_from_slice(&shapes[0]);
    let dtype = torch(py)?.getattr(dt.name())?;
    let t = threads_of(None)?;
    alloc(py, &dtype, &shape, |dst| {
        let bytes: Vec<&[u8]> = arrays.iter().map(|a| a.bytes()).collect();
        stack_bytes(&shapes, &bytes, &shape, dst, t).map_err(|e| match e {
            StackError::Entry(k) => Error::Runtime(format!(
                "stack expects each tensor to be equal size, but got {:?} at entry 0 and {:?} at \
                 entry {k}",
                shapes[0], shapes[k]
            )),
            StackError::Out(want) => Error::Runtime(format!("stacked shape {want:?}")),
            StackError::Kernel(e) => e,
        })
    })
}

fn stacked_affines<'py>(
    py: Python<'py>,
    items: &[&Subject<'static>],
    key: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let mut flat: Vec<f64> = Vec::with_capacity(items.len() * 16);
    for s in items {
        flat.extend(s.image(key).map_err(err)?.affine().iter().flatten());
    }
    Ok(numpy::PyArray1::from_vec(py, flat)
        .reshape([items.len(), 4, 4])?
        .into_any())
}

/// The batch of `subjects`; with `lifted` (one per subject), images' data and affine are those.
pub fn collate<'py>(
    py: Python<'py>,
    subjects: &[Bound<'py, PyAny>],
    lifted: Option<&[&Subject<'static>]>,
) -> PyResult<Bound<'py, PyDict>> {
    let copier = py.import("copy")?;
    let out = PyDict::new(py);
    let first = subjects[0].cast::<PyDict>()?;
    for key in first.keys() {
        let column = subjects
            .iter()
            .map(|s| s.get_item(&key))
            .collect::<PyResult<Vec<_>>>()?;
        let value = match lifted {
            None => stack_values(py, column)?,
            Some(items) if column[0].is_instance_of::<ImageCore>() => {
                let name: String = key.extract()?;
                let image = PyDict::new(py);
                for ik in column[0].cast::<PyDict>()?.keys() {
                    let v = match ik.extract::<String>().ok().as_deref() {
                        Some("data") => stacked_data(py, items, &name)?,
                        Some("affine") => stacked_affines(py, items, &name)?,
                        _ => {
                            let c = column
                                .iter()
                                .map(|v| v.get_item(&ik))
                                .collect::<PyResult<Vec<_>>>()?;
                            stack_values(
                                py,
                                copier
                                    .call_method1("deepcopy", (PyList::new(py, c)?,))?
                                    .extract()?,
                            )?
                        }
                    };
                    image.set_item(&ik, v)?;
                }
                image.into_any()
            }
            Some(_) => {
                let copied = copier.call_method1("deepcopy", (PyList::new(py, column)?,))?;
                stack_values(py, copied.extract()?)?
            }
        };
        out.set_item(&key, value)?;
    }
    Ok(out)
}

/// `SubjectsLoader`'s default collate over Python subjects.
#[pyfunction]
fn plane_collate<'py>(subjects: Vec<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyDict>> {
    let first = subjects.first().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("collate expects a non-empty list")
    })?;
    collate(first.py(), &subjects, None)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_collate, m)?)
}
