//! The subject's image queries and pickling, shared by `SubjectCore`'s methods: which entries
//! are images (filtered as `get_images_dict` filters), name checks, and the reduce/rebuild pair.

use super::image::ImageCore;
use super::subject::{SubjectCore, dict};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyTuple, PyType};
use std::sync::atomic::Ordering;

/// The plane's `ScalarImage` class, bound once by the Python package (`intensity_only` filter).
pub static SCALAR: PyOnceLock<Py<PyType>> = PyOnceLock::new();

fn contains(seq: Option<&Bound<'_, PyAny>>, name: &Bound<'_, PyAny>) -> PyResult<bool> {
    seq.map_or(Ok(true), |s| s.contains(name))
}

/// `(name, image)` of the subject's images, filtered as `get_images_dict` filters.
pub fn images<'py>(
    slf: &Bound<'py, SubjectCore>,
    intensity_only: bool,
    include: Option<&Bound<'py, PyAny>>,
    exclude: Option<&Bound<'py, PyAny>>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    let scalar = if intensity_only {
        Some(
            SCALAR
                .get(slf.py())
                .ok_or_else(|| PyTypeError::new_err("spectramr.data.plane is not imported"))?
                .bind(slf.py()),
        )
    } else {
        None
    };
    let mut out = Vec::new();
    for (k, v) in dict(slf)?.iter() {
        let is_image = match scalar {
            Some(cls) => v.is_instance(cls)?,
            None => v.is_instance_of::<ImageCore>(),
        };
        if is_image && contains(include, &k)? && !(exclude.is_some() && contains(exclude, &k)?) {
            out.push((k, v));
        }
    }
    Ok(out)
}

pub fn check_name(name: &Bound<'_, PyAny>) -> PyResult<()> {
    if !name.is_instance_of::<pyo3::types::PyString>() {
        return Err(PyValueError::new_err(format!(
            "The image name must be a string, not {}",
            name.get_type()
        )));
    }
    Ok(())
}

/// Pickled as (class, entries, attributes, draws); tensors go through torch's reducer.
pub fn reduce<'py>(slf: &Bound<'py, SubjectCore>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let items: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> = dict(slf)?.iter().collect();
    let args = (
        items,
        slf.getattr("__dict__")?,
        slf.get().draws.load(Ordering::Relaxed),
    );
    PyTuple::new(
        py,
        [
            slf.get_type().getattr("_plane_rebuild")?,
            args.into_pyobject(py)?.into_any(),
        ],
    )
}

pub fn rebuild<'py>(
    cls: &Bound<'py, PyType>,
    items: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    attrs: &Bound<'py, PyAny>,
    draws: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let new = cls
        .call_method1("__new__", (cls,))?
        .cast_into::<SubjectCore>()?;
    for (k, v) in items {
        dict(&new)?.set_item(k, v)?;
    }
    new.getattr("__dict__")?.call_method1("update", (attrs,))?;
    new.get().draws.store(draws, Ordering::Relaxed);
    Ok(new.into_any())
}

/// Bind the plane's `ScalarImage` class (called once by `spectramr.data.plane`).
#[pyfunction]
pub fn _plane_bind(py: Python<'_>, scalar_image: Bound<'_, PyType>) -> PyResult<()> {
    let _ = SCALAR.set(py, scalar_image.unbind());
    Ok(())
}
