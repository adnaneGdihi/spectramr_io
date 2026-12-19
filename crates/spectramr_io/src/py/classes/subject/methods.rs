//! `SubjectCore`'s Python methods: the owner's `Subject` API over the dict, and the plane's
//! `_plane_*` protocol (draw count, links, copies, pickling).

use super::super::super::super::collate::links::{self, Links};
use super::super::super::plane::err;
use super::super::image::ImageCore;
use super::super::subject_geom;
use super::super::subject_items::{self, check_name, images};
use super::{SubjectCore, dict};
use pyo3::exceptions::{PyAttributeError, PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple, PyType};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

#[pymethods]
impl SubjectCore {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        SubjectCore {
            draws: AtomicU64::new(0),
            links: Mutex::new(Links::new()),
            watches: Mutex::new(Vec::new()),
        }
    }

    /// The number of images (not of entries), as the owner's.
    fn __len__(slf: &Bound<'_, Self>) -> PyResult<usize> {
        Ok(images(slf, false, None, None)?.len())
    }

    fn __getattr__<'py>(
        slf: &Bound<'py, Self>,
        item: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        dict(slf)?.get_item(item)?.ok_or_else(|| {
            let cls = slf
                .get_type()
                .name()
                .map(|n| n.to_string())
                .unwrap_or_default();
            PyAttributeError::new_err(format!(
                "{cls} has no attribute {}",
                item.repr().map(|r| r.to_string()).unwrap_or_default()
            ))
        })
    }

    fn update_attributes(slf: &Bound<'_, Self>) -> PyResult<()> {
        slf.getattr("__dict__")?
            .call_method1("update", (dict(slf)?,))?;
        Ok(())
    }

    #[pyo3(signature = (intensity_only=true, include=None, exclude=None))]
    fn get_images_dict<'py>(
        slf: &Bound<'py, Self>,
        intensity_only: bool,
        include: Option<&Bound<'py, PyAny>>,
        exclude: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(slf.py());
        for (k, v) in images(slf, intensity_only, include, exclude)? {
            d.set_item(k, v)?;
        }
        Ok(d)
    }

    #[pyo3(signature = (intensity_only=true, include=None, exclude=None))]
    fn get_images<'py>(
        slf: &Bound<'py, Self>,
        intensity_only: bool,
        include: Option<&Bound<'py, PyAny>>,
        exclude: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            slf.py(),
            images(slf, intensity_only, include, exclude)?
                .into_iter()
                .map(|(_, v)| v),
        )
    }

    fn get_images_names<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyList>> {
        PyList::new(
            slf.py(),
            images(slf, false, None, None)?.into_iter().map(|(k, _)| k),
        )
    }

    fn get_first_image<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        images(slf, false, None, None)?
            .into_iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| pyo3::exceptions::PyIndexError::new_err("list index out of range"))
    }

    fn get_image<'py>(
        slf: &Bound<'py, Self>,
        image_name: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let v = dict(slf)?
            .get_item(image_name)?
            .ok_or_else(|| PyKeyError::new_err(image_name.clone().unbind()))?;
        if !v.is_instance_of::<ImageCore>() {
            return Err(PyKeyError::new_err(format!(
                "{} is not an image",
                image_name.repr()?
            )));
        }
        Ok(v)
    }

    fn add_image(
        slf: &Bound<'_, Self>,
        image: &Bound<'_, PyAny>,
        image_name: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        if !image.is_instance_of::<ImageCore>() {
            return Err(PyValueError::new_err(format!(
                "Image must be an instance of Image, not {}",
                image.get_type()
            )));
        }
        check_name(image_name)?;
        dict(slf)?.set_item(image_name, image)?;
        Self::update_attributes(slf)
    }

    fn remove_image(slf: &Bound<'_, Self>, image_name: &Bound<'_, PyAny>) -> PyResult<()> {
        check_name(image_name)?;
        dict(slf)?.del_item(image_name)?;
        slf.as_any()
            .delattr(image_name.cast::<pyo3::types::PyString>()?)
    }

    fn is_2d(slf: &Bound<'_, Self>) -> PyResult<bool> {
        for (_, v) in images(slf, false, None, None)? {
            if !v.call_method0("is_2d")?.is_truthy()? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    #[getter]
    fn shape<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        subject_geom::consistent(slf, "shape", 1e-6, 1e-6)?;
        Self::get_first_image(slf)?.getattr("shape")
    }

    #[getter]
    fn spatial_shape<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        subject_geom::consistent(slf, "spatial_shape", 1e-6, 1e-6)?;
        Self::get_first_image(slf)?.getattr("spatial_shape")
    }

    #[getter]
    fn spacing<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        subject_geom::consistent(slf, "spacing", 1e-6, 1e-6)?;
        Self::get_first_image(slf)?.getattr("spacing")
    }

    #[pyo3(signature = (attribute, relative_tolerance=1e-6, absolute_tolerance=1e-6))]
    fn check_consistent_attribute(
        slf: &Bound<'_, Self>,
        attribute: &str,
        relative_tolerance: f64,
        absolute_tolerance: f64,
    ) -> PyResult<()> {
        subject_geom::consistent(slf, attribute, relative_tolerance, absolute_tolerance)
    }

    fn check_consistent_spatial_shape(slf: &Bound<'_, Self>) -> PyResult<()> {
        subject_geom::consistent(slf, "spatial_shape", 1e-6, 1e-6)
    }

    fn check_consistent_orientation(slf: &Bound<'_, Self>) -> PyResult<()> {
        subject_geom::consistent(slf, "orientation", 1e-6, 1e-6)
    }

    fn check_consistent_affine(slf: &Bound<'_, Self>) -> PyResult<()> {
        subject_geom::consistent(slf, "affine", 1e-6, 1e-6)
    }

    fn add_transform(
        slf: &Bound<'_, Self>,
        transform: &Bound<'_, PyAny>,
        parameters_dict: &Bound<'_, PyAny>,
    ) -> PyResult<()> {
        let entry = (transform.getattr("name")?, parameters_dict);
        slf.getattr("applied_transforms")?
            .call_method1("append", (entry,))?;
        Ok(())
    }

    fn clear_history(slf: &Bound<'_, Self>) -> PyResult<()> {
        slf.setattr("applied_transforms", PyList::empty(slf.py()))
    }

    fn load(slf: &Bound<'_, Self>) -> PyResult<()> {
        for (_, v) in images(slf, false, None, None)? {
            v.call_method0("load")?;
        }
        Ok(())
    }

    fn unload(slf: &Bound<'_, Self>) -> PyResult<()> {
        for (_, v) in images(slf, false, None, None)? {
            v.call_method0("unload")?;
        }
        Ok(())
    }

    /// The index of this subject's next random draw.
    fn _plane_next_draw(&self) -> u64 {
        self.draws.fetch_add(1, Ordering::Relaxed)
    }

    #[getter]
    fn _plane_draws(&self) -> u64 {
        self.draws.load(Ordering::Relaxed)
    }

    #[setter(_plane_draws)]
    fn set_plane_draws(&self, n: u64) {
        self.draws.store(n, Ordering::Relaxed)
    }

    /// The declared aliases `(name, of)`: `name` serves the image `of` again.
    #[getter]
    fn _plane_links(&self) -> Links {
        self.links()
    }

    /// Checked against the subject's keys (`collate::links::check`) before they are kept.
    #[setter(_plane_links)]
    fn set_plane_links(slf: &Bound<'_, Self>, value: Links) -> PyResult<()> {
        let keys: Vec<String> = dict(slf)?
            .keys()
            .iter()
            .filter_map(|k| k.extract().ok())
            .collect();
        links::check(&value, &keys).map_err(err)?;
        let mut watches = slf.get().watches();
        watches.retain(|(n, o, _, _)| value.iter().any(|(a, b)| a == n && b == o));
        slf.get().put_watches(watches);
        slf.get().put_links(value);
        Ok(())
    }

    /// A copy for the transform protocol: images copy-on-write (`deep=False`) or with their own
    /// data, every other value deep-copied through `memo`.
    #[pyo3(signature = (deep, memo=None))]
    fn _plane_copy<'py>(
        slf: &Bound<'py, Self>,
        deep: bool,
        memo: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        subject_geom::copy(slf, deep, memo)
    }

    /// Give every copy-on-write image its own buffer; images over one tensor (a dataset link)
    /// get one copy between them.
    fn _plane_materialize(slf: &Bound<'_, Self>) -> PyResult<()> {
        let mut copies: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)> = Vec::new();
        for (_, v) in images(slf, false, None, None)? {
            let image = v.cast::<ImageCore>()?;
            if !image.get().is_shared() {
                continue;
            }
            let data = v.cast::<PyDict>()?.get_item("data")?;
            let done = data
                .as_ref()
                .and_then(|d| copies.iter().find(|(old, _)| old.is(d)));
            if let Some((_, new)) = done {
                v.cast::<PyDict>()?.set_item("data", new)?;
                image.get().set_shared(false);
                continue;
            }
            v.call_method0("_plane_materialize")?;
            if let (Some(old), Some(new)) = (data, v.cast::<PyDict>()?.get_item("data")?) {
                copies.push((old, new));
            }
        }
        Ok(())
    }

    fn __deepcopy__<'py>(
        slf: &Bound<'py, Self>,
        memo: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let new = subject_geom::copy(slf, true, Some(memo))?;
        memo.set_item(slf.as_ptr() as usize, &new)?;
        Ok(new)
    }

    fn __reduce__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        subject_items::reduce(slf)
    }

    #[classmethod]
    fn _plane_rebuild<'py>(
        cls: &Bound<'py, PyType>,
        items: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
        attrs: &Bound<'py, PyAny>,
        draws: u64,
    ) -> PyResult<Bound<'py, PyAny>> {
        subject_items::rebuild(cls, items, attrs, draws)
    }
}
