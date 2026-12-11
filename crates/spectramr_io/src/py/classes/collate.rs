//! The loader's collate: torchio's batch layout from a list of subjects, one walk for both paths.
//!
//! Per key of the first subject, in its order: a tensor field is stacked (`plane_stack`), a numpy
//! field stacked and returned as numpy, a dict (an image) walked key by key, numbers become one
//! `torch.tensor`, anything else a list. When the items come from the stages (`Lifted`), an
//! image's `data` and `affine` are the stages' arrays, stacked into one new tensor with the GIL
//! released, and the subject supplies only the other keys (deep-copied, as the item copy the
//! Python path makes).
//!
//! Peak memory: `B x (sum over the batch's distinct buffers of one sample's bytes)` beside the
//! samples it reads: a group of linked keys counts once, an unlinked key once each. No scratch;
//! the stack writes each new tensor once (`kernels::math::stack`, GIL released, `scoped_par` or
//! inline, so no global pool). Equivalence: bitwise per key with `torch.stack` of the samples.
//!
//! Aliases come from the subjects' declared links (`SubjectCore._plane_links`, the dataset item's
//! `Item.links`), never from addresses: a link every sample declares groups an image with its
//! root, and the group's `data` is stacked once. The link is honoured only where, in every
//! sample, both images' `data` read the same bytes (address, shape, strides, dtype); otherwise
//! each key is stacked on its own, as without links. A member's batch `data` is the root's tensor
//! where every sample held one tensor object, else a view of it.

use super::super::super::core::error::Error;
use super::super::super::sample::subject::Subject;
use super::super::collate::stack_tensors;
use super::super::plane::err;
use super::image::ImageCore;
use super::link_watch;
use super::loader::{plane_stack, stack_new};
use super::slab::Dest;
use super::tensor::torch;
use numpy::{PyArrayMethods, PyUntypedArray};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList};

mod aliases;
use aliases::Aliases;

/// An image's batch dict with `data` given: the other entries as `stack_values` walks them.
fn image_with<'py>(
    py: Python<'py>,
    column: &[Bound<'py, PyAny>],
    data: Bound<'py, PyAny>,
    dest: &Dest<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let out = PyDict::new(py);
    for k in column[0].cast::<PyDict>()?.keys() {
        if k.extract::<String>().ok().as_deref() == Some("data") {
            out.set_item(&k, &data)?;
            continue;
        }
        let c = column
            .iter()
            .map(|v| v.get_item(&k))
            .collect::<PyResult<Vec<_>>>()?;
        out.set_item(&k, stack_values(py, c, dest)?)?;
    }
    Ok(out.into_any())
}

/// `_stack`: the batch value of one field across the samples, its tensors in `dest` (pinned, as
/// torch's `pin_memory` leaves a batch, when `dest` pins); numpy values stay pageable numpy.
pub fn stack_values<'py>(
    py: Python<'py>,
    values: Vec<Bound<'py, PyAny>>,
    dest: &Dest<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let first = &values[0];
    if first.is_instance(&torch(py)?.getattr("Tensor")?)? {
        return stack_tensors(&values, None, None, dest);
    }
    if first.cast::<PyUntypedArray>().is_ok() {
        let np = py.import("numpy")?;
        let from = torch(py)?.getattr("from_numpy")?;
        let ts = values
            .iter()
            .map(|a| from.call1((np.call_method1("ascontiguousarray", (a,))?,)))
            .collect::<PyResult<Vec<_>>>()?;
        return plane_stack(ts, false)?.call_method0("numpy");
    }
    if first.is_instance_of::<PyDict>() {
        let out = PyDict::new(py);
        for key in first.cast::<PyDict>()?.keys() {
            let column = values
                .iter()
                .map(|v| v.get_item(&key))
                .collect::<PyResult<Vec<_>>>()?;
            out.set_item(&key, stack_values(py, column, dest)?)?;
        }
        return Ok(out.into_any());
    }
    let list = PyList::new(py, &values)?;
    if first.is_instance_of::<PyInt>()
        || first.is_instance_of::<PyFloat>()
        || first.is_instance_of::<PyBool>()
    {
        let t = torch(py)?.call_method1("tensor", (list,))?;
        return dest.adopt(py, t);
    }
    Ok(list.into_any())
}

/// The images' arrays of `key` stacked into one new tensor (torch.stack's checks and messages).
fn stacked_data<'py>(
    py: Python<'py>,
    items: &[&Subject<'static>],
    key: &str,
    dest: &Dest<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let arrays = items
        .iter()
        .map(|s| s.image(key).map(|i| i.data()))
        .collect::<Result<Vec<_>, Error>>()
        .map_err(err)?;
    let names: Vec<String> = arrays.iter().map(|a| a.dtype().torch_name()).collect();
    let shapes: Vec<Vec<usize>> = arrays.iter().map(|a| a.shape().to_vec()).collect();
    let bytes: Vec<&[u8]> = arrays.iter().map(|a| a.bytes()).collect();
    let dtype = torch(py)?.getattr(arrays[0].dtype().name())?;
    stack_new(py, &dtype, &names, &shapes, &bytes, dest)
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
/// Each distinct tensor buffer is written once into `dest` (pageable, pinned, or the batch's
/// pinned slab), so a linked group stays one buffer.
pub fn collate<'py>(
    py: Python<'py>,
    subjects: &[Bound<'py, PyAny>],
    lifted: Option<&[&Subject<'static>]>,
    dest: &Dest<'py>,
) -> PyResult<Bound<'py, PyDict>> {
    subjects.iter().try_for_each(link_watch::check)?;
    let copier = py.import("copy")?;
    let out = PyDict::new(py);
    let first = subjects[0].cast::<PyDict>()?;
    let mut aliases = Aliases::of(subjects, lifted)?;
    for key in first.keys() {
        let column = subjects
            .iter()
            .map(|s| s.get_item(&key))
            .collect::<PyResult<Vec<_>>>()?;
        let name = key.extract::<String>().unwrap_or_default();
        let value = match lifted {
            None => {
                let grouped = aliases.data(&name, || {
                    let data = column
                        .iter()
                        .map(|v| v.get_item("data"))
                        .collect::<PyResult<Vec<_>>>()?;
                    stack_tensors(&data, None, None, dest)
                })?;
                match grouped {
                    Some(data) => image_with(py, &column, data, dest)?,
                    None => stack_values(py, column, dest)?,
                }
            }
            Some(items) if column[0].is_instance_of::<ImageCore>() => {
                let name: String = key.extract()?;
                let image = PyDict::new(py);
                for ik in column[0].cast::<PyDict>()?.keys() {
                    let v = match ik.extract::<String>().ok().as_deref() {
                        Some("data") => {
                            match aliases.data(&name, || stacked_data(py, items, &name, dest))? {
                                Some(data) => data,
                                None => stacked_data(py, items, &name, dest)?,
                            }
                        }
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
                                dest,
                            )?
                        }
                    };
                    image.set_item(&ik, v)?;
                }
                image.into_any()
            }
            Some(_) => {
                let copied = copier.call_method1("deepcopy", (PyList::new(py, column)?,))?;
                stack_values(py, copied.extract()?, dest)?
            }
        };
        out.set_item(&key, value)?;
    }
    Ok(out)
}

/// `SubjectsLoader`'s default collate over Python subjects; with `pin`, one pinned buffer per
/// distinct storage (the loader's pass carves them from one slab instead).
#[pyfunction]
#[pyo3(signature = (subjects, pin=false))]
fn plane_collate<'py>(subjects: Vec<Bound<'py, PyAny>>, pin: bool) -> PyResult<Bound<'py, PyDict>> {
    let first = subjects.first().ok_or_else(|| {
        pyo3::exceptions::PyValueError::new_err("collate expects a non-empty list")
    })?;
    collate(first.py(), &subjects, None, &Dest::new(pin))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_collate, m)?)
}
