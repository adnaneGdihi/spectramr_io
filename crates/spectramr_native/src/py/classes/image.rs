//! `ImageCore`: the dict-based core of the plane's `Image`, `ScalarImage` and `LabelMap`.
//!
//! The image is a `dict` (as `data/volumes/image.py::Image` and torchio's are), so `image[DATA]`,
//! `dict(image)` and `.items()` see the keys `data`, `affine`, `type`, `path`, `stem` and the
//! user's extra keys. The data entry is a torch tensor; it is the one owner of the voxels. A
//! tensor the caller hands to `set_data` is adopted as is (no copy, the reference keeps it
//! alive); a native operation's output is a tensor over a Rust buffer (`tensor::alloc`).
//! `shared` marks an image whose tensor is still the input subject's after a copy-on-write copy
//! (`SubjectCore._plane_copy`): `_plane_materialize` gives it its own buffer before anything may
//! write to it. Geometry comes from `sample::geometry` on the affine. Lazy, path-backed images
//! (not loaded) delegate shape and affine to the Python class (`_lazy_shape`, `_lazy_affine`).

use super::super::super::sample::geometry;
use super::super::plane::err;
pub use super::image_ops::affine_of;
use super::image_ops::{self, own_copy};

use pyo3::exceptions::{PyKeyError, PyRuntimeError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple, PyType};
use std::sync::atomic::{AtomicBool, Ordering};

pub const PROTECTED: [&str; 5] = ["data", "affine", "type", "path", "stem"];

#[pyclass(name = "ImageCore", module = "spectramr_native", subclass, extends = PyDict, frozen)]
pub struct ImageCore {
    pub(super) loaded: AtomicBool,
    pub(super) shared: AtomicBool,
}

/// The instance as its dict (ImageCore extends dict, so the cast always succeeds).
pub(super) fn dict<'a, 'py>(slf: &'a Bound<'py, ImageCore>) -> PyResult<&'a Bound<'py, PyDict>> {
    Ok(slf.as_any().cast::<PyDict>()?)
}

impl ImageCore {
    pub fn is_shared(&self) -> bool {
        self.shared.load(Ordering::Relaxed)
    }

    pub fn set_shared(&self, v: bool) {
        self.shared.store(v, Ordering::Relaxed);
    }

    pub fn is_loaded_flag(&self) -> bool {
        self.loaded.load(Ordering::Relaxed)
    }
}

#[pymethods]
impl ImageCore {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        ImageCore {
            loaded: AtomicBool::new(false),
            shared: AtomicBool::new(false),
        }
    }

    fn __getitem__<'py>(
        slf: &Bound<'py, Self>,
        key: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if let Some(v) = dict(slf)?.get_item(key)? {
            return Ok(v);
        }
        let k: Option<String> = key.extract().ok();
        if matches!(k.as_deref(), Some("data" | "affine")) {
            slf.call_method0("load")?;
            if let Some(v) = dict(slf)?.get_item(key)? {
                return Ok(v);
            }
        }
        Err(PyKeyError::new_err(key.clone().unbind()))
    }

    #[getter]
    fn is_loaded(&self) -> bool {
        self.is_loaded_flag()
    }

    #[getter]
    fn _loaded(&self) -> bool {
        self.is_loaded_flag()
    }

    #[setter(_loaded)]
    fn set_loaded(&self, v: bool) {
        self.loaded.store(v, Ordering::Relaxed);
    }

    #[getter]
    fn _plane_shared(&self) -> bool {
        self.is_shared()
    }

    /// The voxels: a `(C, X, Y, Z)` tensor; a path-backed image is read on first access.
    #[getter]
    fn data<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(v) = dict(slf)?.get_item("data")?.filter(|v| !v.is_none()) {
            return Ok(v);
        }
        slf.call_method0("load")?;
        dict(slf)?
            .get_item("data")?
            .filter(|v| !v.is_none())
            .ok_or_else(|| PyRuntimeError::new_err("the image has no data after loading"))
    }

    #[setter(data)]
    fn set_data_attr(slf: &Bound<'_, Self>, tensor: &Bound<'_, PyAny>) -> PyResult<()> {
        Self::set_data(slf, tensor)
    }

    #[getter]
    fn tensor<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::data(slf)
    }

    /// Adopt `tensor` (a torch tensor or numpy array, 4-D) as the voxels without copying it.
    fn set_data(slf: &Bound<'_, Self>, tensor: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = image_ops::checked_tensor(slf.as_any(), tensor)?;
        dict(slf)?.set_item("data", v)?;
        let me = slf.get();
        me.loaded.store(true, Ordering::Relaxed);
        me.set_shared(false);
        Ok(())
    }

    /// The 4x4 float64 affine (an array the caller may edit in place, as the owner's).
    #[getter]
    fn affine<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if !slf.get().is_loaded_flag() {
            return slf.call_method0("_lazy_affine");
        }
        match dict(slf)?.get_item("affine")?.filter(|v| !v.is_none()) {
            Some(a) => Ok(a),
            None => {
                slf.call_method0("load")?;
                Self::__getitem__(slf, PyString::new(slf.py(), "affine").as_any())
            }
        }
    }

    #[setter(affine)]
    fn set_affine(slf: &Bound<'_, Self>, matrix: &Bound<'_, PyAny>) -> PyResult<()> {
        dict(slf)?.set_item("affine", image_ops::affine_matrix(matrix)?)
    }

    #[getter]
    #[pyo3(name = "type")]
    fn image_type<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::__getitem__(slf, PyString::new(slf.py(), "type").as_any())
    }

    #[getter]
    fn shape<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if !slf.get().is_loaded_flag() && dict(slf)?.get_item("data")?.is_none_or(|d| d.is_none()) {
            return slf.call_method0("_lazy_shape");
        }
        let s: Vec<usize> = Self::data(slf)?.getattr("shape")?.extract()?;
        Ok(PyTuple::new(slf.py(), s)?.into_any())
    }

    #[getter]
    fn spatial_shape<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let s = Self::shape(slf)?;
        let t = s.cast::<PyTuple>()?;
        Ok(t.get_slice(1, t.len()).into_any())
    }

    #[getter]
    fn num_channels(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Self::data(slf)?.len()
    }

    fn is_2d(slf: &Bound<'_, Self>) -> PyResult<bool> {
        let s: Vec<usize> = Self::shape(slf)?.extract()?;
        Ok(s.last() == Some(&1))
    }

    #[getter]
    fn spacing(slf: &Bound<'_, Self>) -> PyResult<(f64, f64, f64)> {
        let s = geometry::spacing(&affine_of(&Self::affine(slf)?)?);
        Ok((s[0], s[1], s[2]))
    }

    #[getter]
    fn origin(slf: &Bound<'_, Self>) -> PyResult<(f64, f64, f64)> {
        let o = geometry::origin(&affine_of(&Self::affine(slf)?)?);
        Ok((o[0], o[1], o[2]))
    }

    /// nibabel's `aff2axcodes` of the affine (None for a dropped axis).
    #[getter]
    fn orientation(
        slf: &Bound<'_, Self>,
    ) -> PyResult<(Option<String>, Option<String>, Option<String>)> {
        let c = geometry::orientation(&affine_of(&Self::affine(slf)?)?).map_err(err)?;
        let s = |x: Option<char>| x.map(String::from);
        Ok((s(c[0]), s(c[1]), s(c[2])))
    }

    #[getter]
    fn orientation_str(slf: &Bound<'_, Self>) -> PyResult<String> {
        let c = geometry::orientation(&affine_of(&Self::affine(slf)?)?).map_err(err)?;
        c.iter()
            .map(|x| {
                x.ok_or_else(|| PyTypeError::new_err("an axis of the affine has no orientation"))
            })
            .collect()
    }

    #[getter]
    fn itemsize(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Self::data(slf)?.call_method0("element_size")?.extract()
    }

    #[getter]
    fn memory(slf: &Bound<'_, Self>) -> PyResult<f64> {
        let s: Vec<usize> = Self::shape(slf)?.extract()?;
        Ok((s.iter().product::<usize>() * Self::itemsize(slf)?) as f64)
    }

    /// The voxels as a numpy array sharing the tensor's memory.
    fn numpy<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        Self::data(slf)?.call_method0("numpy")
    }

    /// Give a copy-on-write image its own buffer (no-op otherwise).
    fn _plane_materialize(slf: &Bound<'_, Self>) -> PyResult<()> {
        if !slf.get().is_shared() {
            return Ok(());
        }
        if let Some(d) = dict(slf)?.get_item("data")?.filter(|v| !v.is_none()) {
            dict(slf)?.set_item("data", own_copy(&d)?)?;
        }
        slf.get().set_shared(false);
        Ok(())
    }

    /// A new image of the same class: same tensor (`shared`) or a copy of it (`deep`), a copy of
    /// the affine, the other entries and attributes shallow (deep-copied when `memo` is given).
    #[pyo3(signature = (deep, memo=None))]
    fn _plane_clone<'py>(
        slf: &Bound<'py, Self>,
        deep: bool,
        memo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        image_ops::clone(slf, deep, memo)
    }

    fn __copy__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let new = Self::_plane_clone(slf, false, None)?;
        new.cast::<ImageCore>()?.get().set_shared(false);
        Ok(new)
    }

    fn __deepcopy__<'py>(
        slf: &Bound<'py, Self>,
        memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let new = Self::_plane_clone(slf, true, Some(memo))?;
        memo.set_item(slf.as_ptr() as usize, &new)?;
        Ok(new)
    }

    /// Pickled as (class, entries, attributes, loaded); the tensor goes through torch's reducer,
    /// so a DataLoader worker ships it through shared memory.
    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        let py = slf.py();
        let items: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)> = dict(slf)?.iter().collect();
        let rebuild = slf.get_type().getattr("_plane_rebuild")?;
        let args = (items, slf.getattr("__dict__")?, slf.get().is_loaded_flag());
        PyTuple::new(py, [rebuild, args.into_pyobject(py)?.into_any()])
    }

    #[classmethod]
    fn _plane_rebuild<'py>(
        cls: &Bound<'py, PyType>,
        items: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
        attrs: &Bound<'py, PyAny>,
        loaded: bool,
    ) -> PyResult<Bound<'py, PyAny>> {
        let new = cls
            .call_method1("__new__", (cls,))?
            .cast_into::<ImageCore>()?;
        for (k, v) in items {
            dict(&new)?.set_item(k, v)?;
        }
        new.getattr("__dict__")?.call_method1("update", (attrs,))?;
        new.get().loaded.store(loaded, Ordering::Relaxed);
        Ok(new.into_any())
    }
}
