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

use super::super::super::collate::links;
use super::super::super::core::error::Error;
use super::super::super::sample::subject::Subject;
use super::super::plane::err;
use super::image::ImageCore;
use super::loader::{plane_stack, stack_new};
use super::subject::SubjectCore;
use super::tensor::torch;
use numpy::{PyArrayMethods, PyUntypedArray};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList};
use std::collections::HashMap;

/// How a tensor is read: address, shape, strides, dtype, whether it requires grad.
type Reads = (usize, Vec<usize>, Vec<isize>, String, bool);

fn reads(t: &Bound<'_, PyAny>) -> PyResult<Reads> {
    Ok((
        t.call_method0("data_ptr")?.extract()?,
        t.getattr("shape")?.extract()?,
        t.call_method0("stride")?.extract()?,
        t.getattr("dtype")?.str()?.extract()?,
        t.getattr("requires_grad")?.is_truthy()?,
    ))
}

/// The `data` tensor of a sample's image `key`, if it holds one.
fn image_data<'py>(s: &Bound<'py, PyAny>, key: &str) -> PyResult<Option<Bound<'py, PyAny>>> {
    let Ok(d) = s.cast::<PyDict>() else {
        return Ok(None);
    };
    let Some(v) = d.get_item(key)? else {
        return Ok(None);
    };
    let Ok(image) = v.cast_into::<PyDict>() else {
        return Ok(None);
    };
    let tensor = torch(s.py())?.getattr("Tensor")?;
    Ok(image
        .get_item("data")?
        .filter(|d| d.is_instance(&tensor).unwrap_or(false)))
}

/// Whether, in every sample, `a` and `b` read the same bytes, and whether they are one object.
fn same_bytes(subjects: &[Bound<'_, PyAny>], a: &str, b: &str) -> PyResult<Option<bool>> {
    let mut one_object = true;
    for s in subjects {
        let (Some(x), Some(y)) = (image_data(s, a)?, image_data(s, b)?) else {
            return Ok(None);
        };
        if reads(&x)? != reads(&y)? {
            return Ok(None);
        }
        one_object &= x.is(&y);
    }
    Ok(Some(one_object))
}

/// The lifted arrays of `a` and `b` are the same bytes in every sample.
fn same_lifted(items: &[&Subject<'static>], a: &str, b: &str) -> bool {
    items.iter().all(|s| match (s.image(a), s.image(b)) {
        (Ok(x), Ok(y)) => {
            let (x, y) = (x.data(), y.data());
            let (bx, by) = (x.bytes(), y.bytes());
            bx.as_ptr() == by.as_ptr()
                && bx.len() == by.len()
                && x.shape() == y.shape()
                && x.dtype() == y.dtype()
        }
        _ => false,
    })
}

/// The batch's alias groups: each honoured member and root, the root it stacks with, whether its
/// samples held the root's tensor object, and each root's stack once made.
#[derive(Default)]
struct Aliases<'py> {
    root: HashMap<String, (String, bool)>,
    stacked: HashMap<String, (String, Bound<'py, PyAny>)>,
}

impl<'py> Aliases<'py> {
    fn of(subjects: &[Bound<'py, PyAny>], lifted: Option<&[&Subject<'static>]>) -> PyResult<Self> {
        let mut per_sample = Vec::with_capacity(subjects.len());
        for s in subjects {
            let Ok(core) = s.cast::<SubjectCore>() else {
                return Ok(Self::default());
            };
            per_sample.push(core.get().links());
        }
        let mut out = Self::default();
        for (name, root) in links::common(&per_sample).map_err(err)? {
            let honoured = match lifted {
                Some(items) => same_lifted(items, &name, &root).then_some(false),
                None => same_bytes(subjects, &name, &root)?,
            };
            if let Some(one_object) = honoured {
                out.root.insert(name, (root.clone(), one_object));
                out.root.entry(root.clone()).or_insert((root, true));
            }
        }
        Ok(out)
    }

    /// The batch `data` of `key`: its group's stack (made by `stack` for the first key of the
    /// group), or `None` when `key` stacks on its own.
    fn data(
        &mut self,
        key: &str,
        stack: impl FnOnce() -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Option<Bound<'py, PyAny>>> {
        let Some((root, _)) = self.root.get(key) else {
            return Ok(None);
        };
        if !self.stacked.contains_key(root) {
            let t = stack()?;
            self.stacked
                .insert(root.clone(), (key.to_owned(), t.clone()));
            return Ok(Some(t));
        }
        let (first, t) = &self.stacked[root];
        let one = |k: &str| self.root.get(k).is_some_and(|(_, o)| *o);
        if one(key) && one(first) {
            Ok(Some(t.clone()))
        } else {
            t.call_method1("view_as", (t,)).map(Some)
        }
    }
}

/// An image's batch dict with `data` given: the other entries as `stack_values` walks them.
fn image_with<'py>(
    py: Python<'py>,
    column: &[Bound<'py, PyAny>],
    data: Bound<'py, PyAny>,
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
        out.set_item(&k, stack_values(py, c)?)?;
    }
    Ok(out.into_any())
}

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
    let names: Vec<String> = arrays.iter().map(|a| a.dtype().torch_name()).collect();
    let shapes: Vec<Vec<usize>> = arrays.iter().map(|a| a.shape().to_vec()).collect();
    let bytes: Vec<&[u8]> = arrays.iter().map(|a| a.bytes()).collect();
    let dtype = torch(py)?.getattr(arrays[0].dtype().name())?;
    stack_new(py, &dtype, &names, &shapes, &bytes)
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
                    plane_stack(data)
                })?;
                match grouped {
                    Some(data) => image_with(py, &column, data)?,
                    None => stack_values(py, column)?,
                }
            }
            Some(items) if column[0].is_instance_of::<ImageCore>() => {
                let name: String = key.extract()?;
                let image = PyDict::new(py);
                for ik in column[0].cast::<PyDict>()?.keys() {
                    let v = match ik.extract::<String>().ok().as_deref() {
                        Some("data") => {
                            match aliases.data(&name, || stacked_data(py, items, &name))? {
                                Some(data) => data,
                                None => stacked_data(py, items, &name)?,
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
