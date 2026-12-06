//! A dataset item handed to Python as one plane `Subject`, built here: each image through
//! `ScalarImage._plane_rebuild` (the state a `ScalarImage(tensor=, affine=)` holds: empty path and
//! stem, type `intensity`, `check_nans` off, the default reader), the subject through
//! `Subject._plane_rebuild` (its entries as attributes, an empty history, draw counter 0), so no
//! Python `__init__` runs per item. `same` links reuse the image object, `shared` links get a new
//! image over the same tensor.
//!
//! Stamps go out by one convention: text stays `str`; ints and int lists become int64 and float arrays
//! float32/float64 tensors without a copy (`tensor::from_array`), bools a torch bool tensor.
//! Equivalence: bitwise the `Subject(**fields)` the Python class built before (entries, order,
//! aliasing, image state, attributes). Peak memory: the item's arrays, moved into tensors.

use super::super::core::error::Error;
use super::super::datasets::item::Item;
use super::super::sample::{Array, Entry as Slot, Kind, Meta};
use super::classes::lift_entries::{affine_array, meta_object};
use super::classes::tensor::{from_array, torch};
use super::plane::err;
use pyo3::exceptions::PyTypeError;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};

/// The plane classes and the default reader, passed by the thin Python class.
pub struct Classes<'py> {
    pub image: Bound<'py, PyAny>,
    /// The `LabelMap` class, for a family that serves label images.
    pub label: Option<Bound<'py, PyAny>>,
    pub subject: Bound<'py, PyAny>,
    pub reader: Bound<'py, PyAny>,
}

pub fn meta_out<'py>(py: Python<'py>, m: &Meta) -> PyResult<Bound<'py, PyAny>> {
    Ok(match m {
        Meta::Str(s) => s.into_pyobject(py)?.into_any(),
        Meta::None => py.None().into_bound(py),
        Meta::Bool(b) => torch(py)?.getattr(intern!(py, "tensor"))?.call1((*b,))?,
        Meta::Int(i) => from_array(py, Array::owned::<i64>(&[], vec![*i]).map_err(err)?)?,
        Meta::List(v) if v.iter().all(|m| matches!(m, Meta::Int(_))) => {
            let ints = v
                .iter()
                .filter_map(|m| if let Meta::Int(i) = m { Some(*i) } else { None })
                .collect();
            from_array(py, Array::owned::<i64>(&[v.len()], ints).map_err(err)?)?
        }
        Meta::Floats { shape, values, f32 } => {
            let a = if *f32 {
                Array::owned(shape, values.iter().map(|&x| x as f32).collect())
            } else {
                Array::owned(shape, values.clone())
            };
            from_array(py, a.map_err(err)?)?
        }
        other => {
            return Err(PyTypeError::new_err(format!(
                "a dataset stamps no {other:?} value"
            )));
        }
    })
}

fn image<'py>(
    c: &Classes<'py>,
    tensor: &Bound<'py, PyAny>,
    affine: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    typed(c, &c.image, "intensity", tensor, affine)
}

fn typed<'py>(
    c: &Classes<'py>,
    class: &Bound<'py, PyAny>,
    kind: &'static str,
    tensor: &Bound<'py, PyAny>,
    affine: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = tensor.py();
    let empty = intern!(py, "");
    let pair = |k: &Bound<'py, PyString>, v: Bound<'py, PyAny>| {
        PyTuple::new(py, [k.clone().into_any(), v])
    };
    let items = PyList::new(
        py,
        [
            pair(intern!(py, "path"), empty.clone().into_any())?,
            pair(intern!(py, "stem"), empty.clone().into_any())?,
            pair(intern!(py, "type"), PyString::new(py, kind).into_any())?,
            pair(intern!(py, "data"), tensor.clone())?,
            pair(intern!(py, "affine"), affine)?,
        ],
    )?;
    let attrs = PyDict::new(py);
    attrs.set_item(intern!(py, "check_nans"), false)?;
    attrs.set_item(intern!(py, "reader"), &c.reader)?;
    attrs.set_item(intern!(py, "path"), py.None())?;
    class.call_method1(intern!(py, "_plane_rebuild"), (items, attrs, true))
}

/// The item as a plane `Subject`, entries in `item.order`.
pub fn subject<'py>(py: Python<'py>, item: Item, c: &Classes<'py>) -> PyResult<Bound<'py, PyAny>> {
    let (slots, _) = item.subject.into_parts();
    let mut slots: Vec<(String, Option<Slot<'static>>)> =
        slots.into_iter().map(|(k, v)| (k, Some(v))).collect();
    let fields = PyDict::new(py);
    for name in &item.order {
        if let Some(l) = item.links.iter().find(|l| l.name == *name) {
            let of = fields
                .get_item(&l.of)?
                .ok_or_else(|| err(Error::Key(l.of.clone())))?;
            let value = if l.same_object {
                of
            } else {
                image(
                    c,
                    &of.getattr(intern!(py, "data"))?,
                    of.getattr(intern!(py, "affine"))?,
                )?
            };
            fields.set_item(name, value)?;
            continue;
        }
        let slot = slots
            .iter_mut()
            .find(|(k, _)| k == name)
            .and_then(|(_, v)| v.take())
            .ok_or_else(|| err(Error::Key(name.clone())))?;
        let value = match slot {
            Slot::Image(img) => {
                let affine = affine_array(py, img.affine())?;
                let label = img.kind == Kind::Label;
                let data = from_array(py, img.into_data())?;
                match (label, &c.label) {
                    (false, _) => image(c, &data, affine)?,
                    (true, Some(cls)) => typed(c, cls, "label", &data, affine)?,
                    (true, None) => {
                        return Err(PyTypeError::new_err(format!(
                            "{name} is a label image and no LabelMap class was given"
                        )));
                    }
                }
            }
            Slot::Meta(m) if item.plain.contains(name) => meta_object(py, &m)?,
            Slot::Meta(m) => meta_out(py, &m)?,
            Slot::Array { data, bool } => {
                let t = from_array(py, data)?;
                if bool {
                    let b = torch(py)?.getattr(intern!(py, "bool"))?;
                    t.call_method1(intern!(py, "view"), (b,))?
                } else {
                    t
                }
            }
        };
        fields.set_item(name, value)?;
    }
    let attrs = fields.copy()?;
    attrs.set_item(intern!(py, "applied_transforms"), PyList::empty(py))?;
    c.subject
        .call_method1(intern!(py, "_plane_rebuild"), (fields.items(), attrs, 0u64))
}
