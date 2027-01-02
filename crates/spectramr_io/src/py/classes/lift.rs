//! The hand-over between a Python `SubjectCore` and the stages' `sample::Subject`, both ways
//! without copying voxels.
//!
//! Lift: each image's tensor is read where it lies (`tensor::readable`: CPU, no autograd,
//! contiguous) and viewed as a borrowed `Array`; [`Lifted`] holds a strong reference to every
//! tensor it views, so the views stay valid while the stages run with the GIL released. Scalar
//! images are the `ScalarImage` instances (the plane's `intensity_only` rule); an image's
//! `path` text rides in its metadata for the stages' error messages. Tensor entries that are not
//! images are lifted too, and so are `str`, `bool`, `int` and `float` entries (`lift_entries`).
//! Hand back: an image whose array a stage replaced gets it as a tensor over the moved `Vec`
//! (`tensor::from_array`, no copy) through `set_data`, as the Python operations did; an affine
//! that changed is set; each history entry becomes `(name, arguments)` through its node's
//! template; the draw counter is written back; entries a stage added, replaced or removed are
//! written or deleted (`lift_entries`), and `update_attributes` runs when a stage asked for it.
//! Peak memory: the stage outputs, nothing else.

use super::super::super::core::geometry::Affine;
use super::super::super::sample::subject::{Entry, Meta, Stage as Record, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::plane::err;
use super::image::{ImageCore, affine_of};
use super::lift_entries::{Held, adopt, affine_array, borrow_tensor, lift_array, put};
use super::lift_sync::{reorder, sync_layout};
use super::meta_py::{As, meta_in, meta_out};
use super::subject::{SubjectCore, dict};
use super::subject_items::SCALAR;
use super::tensor::from_array;

use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};

pub struct Lifted {
    pub subject: Subject<'static>,
    /// The tensors the borrowed arrays view, alive as long as the subject.
    held: Vec<Held>,
    /// Each lifted image's name and input affine (to tell which affines a stage changed).
    pub(super) affines: Vec<(String, Affine)>,
    /// Each lifted image's sources, for a re-lift after a Python step (`Kept`).
    sources: Vec<Source>,
    /// The names of the lifted tensor entries that are not images.
    pub(super) arrays: Vec<String>,
    /// The lifted scalar and text entries, as lifted (to tell which a stage wrote).
    pub(super) metas: Vec<(String, Meta)>,
}

/// The Python objects an image was lifted from: the image, its data tensor (as read), its affine
/// and the data's layout.
struct Source {
    name: String,
    image: Py<PyAny>,
    data: Py<PyAny>,
    affine: Py<PyAny>,
    layout: Layout,
}

/// What an in-place step can change on a tensor at the same address (address, shape, strides,
/// whether it requires grad): any change sends the image through `readable` again.
#[derive(PartialEq)]
struct Layout(usize, Vec<usize>, Vec<isize>, bool);

impl Layout {
    /// The layout of `h` as read: no grad (`readable` refuses it); only the strides are asked.
    fn read(h: &Held, py: Python<'_>) -> PyResult<Layout> {
        let stride = h.t.bind(py).call_method0("stride")?.extract()?;
        Ok(Layout(h.ptr, h.shape.clone(), stride, false))
    }

    fn of(t: &Bound<'_, PyAny>) -> PyResult<Layout> {
        Ok(Layout(
            t.call_method0("data_ptr")?.extract()?,
            t.getattr("shape")?.extract()?,
            t.call_method0("stride")?.extract()?,
            t.getattr("requires_grad")?.is_truthy()?,
        ))
    }
}

/// What a hand-back left as it was lifted (data still the lifted tensor, affine unchanged): a
/// re-lift after a Python step reuses such an image when the step left its image, tensor,
/// affine and the tensor's layout in place, and reads every other image afresh.
#[derive(Default)]
pub struct Kept {
    images: Vec<(Source, Image<'static>)>,
    held: Vec<Held>,
}

impl Lifted {
    /// This lift's images replaced by `subject`'s own (owned) arrays: handing it back compares
    /// affines with this lift's inputs, as a stage run on this lift would.
    pub fn derive(&self, subject: Subject<'static>) -> Lifted {
        Lifted {
            subject,
            held: Vec::new(),
            affines: self.affines.clone(),
            sources: Vec::new(),
            arrays: self.arrays.clone(),
            metas: self.metas.clone(),
        }
    }

    pub fn new(subject: &Bound<'_, PyAny>) -> PyResult<Lifted> {
        Lifted::relift(subject, Kept::default())
    }

    /// The lift of `subject`, reusing the images of `kept` a Python step left in place.
    pub fn relift(subject: &Bound<'_, PyAny>, mut kept: Kept) -> PyResult<Lifted> {
        let py = subject.py();
        let scalar = SCALAR
            .get(py)
            .ok_or_else(|| PyTypeError::new_err("spectramr_io is not imported"))?
            .bind(py);
        let core = subject.cast::<SubjectCore>()?;
        let mut held = std::mem::take(&mut kept.held);
        let (mut entries, mut affines, mut sources) = (Vec::new(), Vec::new(), Vec::new());
        let (mut arrays, mut metas) = (Vec::new(), Vec::new());
        for (k, v) in dict(core)?.iter() {
            if !v.is_instance_of::<ImageCore>() {
                if let Some(e) = lift_array(&v, &mut held)? {
                    let name: String = k.extract()?;
                    arrays.push(name.clone());
                    entries.push((name, e));
                } else if let Some(m) = meta_in(&v, true)? {
                    let name: String = k.extract()?;
                    metas.push((name.clone(), m.clone()));
                    entries.push((name, Entry::Meta(m)));
                } else if v.is_exact_instance_of::<PyList>() || v.is_exact_instance_of::<PyTuple>()
                {
                    // A list or tuple is meant for a stage; one that cannot lift is refused, not
                    // hidden. Any other unliftable entry stays on the Python side, untouched.
                    return Err(PyTypeError::new_err(format!(
                        "subject entry {} is a {} the plane cannot lift: a list or tuple holds \
                         only str, bool, int64, float and None",
                        k.repr()?,
                        v.get_type().name()?
                    )));
                }
                continue;
            }
            let name: String = k.extract()?;
            let data_obj = v.getattr("data")?;
            let affine_obj = v.getattr("affine")?;
            let reuse = kept.images.iter().position(|(s, _)| {
                s.name == name && s.image.is(&v) && s.data.is(&data_obj) && s.affine.is(&affine_obj)
            });
            if let Some(at) = reuse {
                let (source, image) = kept.images.swap_remove(at);
                if Layout::of(&data_obj)? == source.layout {
                    affines.push((name.clone(), *image.affine()));
                    sources.push(source);
                    entries.push((name, Entry::Image(image)));
                    continue;
                }
            }
            let data = borrow_tensor(&data_obj, "image data", &mut held)?;
            // The tensor read (`readable`: the data, or its contiguous copy) is the one kept.
            let last = held.last().expect("borrow_tensor holds what it read");
            let data_obj = last.t.bind(py).clone();
            let layout = Layout::read(last, py)?;
            let affine = affine_of(&affine_obj)?;
            let kind = if v.is_instance(scalar)? {
                Kind::Scalar
            } else {
                Kind::Label
            };
            let mut image = Image::held(data, affine, kind, Domain::Image).map_err(err)?;
            image.meta.push((
                "path".into(),
                Meta::Str(v.getattr("path")?.str()?.to_string()),
            ));
            if let Some(layout) = v
                .cast::<pyo3::types::PyDict>()?
                .get_item("complex_layout")?
                && let Ok(text) = layout.extract::<String>()
            {
                image.meta.push(("complex_layout".into(), Meta::Str(text)));
            }
            affines.push((name.clone(), affine));
            sources.push(Source {
                name: name.clone(),
                image: v.clone().unbind(),
                data: data_obj.unbind(),
                affine: affine_obj.unbind(),
                layout,
            });
            entries.push((name, Entry::Image(image)));
        }
        let subject = Subject::new(entries).map_err(err)?;
        Ok(Lifted {
            subject,
            held,
            affines,
            sources,
            arrays,
            metas,
        })
    }

    /// Write the stages' results into `target` (a subject holding images of the same names):
    /// replaced data, changed affines, history entries, the draw counter. What was left as
    /// lifted comes back for a re-lift (`Kept`).
    pub fn hand_back<'py>(
        mut self,
        target: &Bound<'py, PyAny>,
        draws: u64,
        owners: &[u32],
        record: &dyn Fn(u32, &Record) -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Kept> {
        let py = target.py();
        let core = target.cast::<SubjectCore>()?;
        let sync = self.subject.wants_sync();
        let (mut entries, history) = self.subject.into_parts();
        let mut moved = super::lift_entries::shared_tensors(py, &mut entries)?;
        let mut take = |name: &str| {
            let at = moved.iter().position(|(n, _)| n == name)?;
            Some(moved.swap_remove(at).1)
        };
        let lifted: Vec<String> = (self.affines.iter().map(|(n, _)| n.clone()))
            .chain(self.arrays.iter().cloned())
            .chain(self.metas.iter().map(|(n, _)| n.clone()))
            .collect();
        for name in &lifted {
            if !entries.iter().any(|(n, _)| n == name) {
                dict(core)?.del_item(name)?;
            }
        }
        let mut shared = Vec::new();
        for src in &self.sources {
            if src.image.bind(py).cast::<ImageCore>()?.get().is_shared() {
                shared.push(src.layout.0);
            }
        }
        let order: Vec<String> = entries.iter().map(|(n, _)| n.clone()).collect();
        let mut kept = Kept::default();
        for (name, entry) in entries {
            let image = match entry {
                // A lifted image keeps the `path` the lift gave it; one a stage built replaces
                // the Python image object (`put`).
                Entry::Image(image)
                    if self.affines.iter().any(|(n, _)| *n == name)
                        && image.meta.iter().any(|(k, _)| k == "path") =>
                {
                    image
                }
                Entry::Array { ref data, .. }
                    if data.is_borrowed() && self.arrays.contains(&name) =>
                {
                    continue;
                }
                Entry::Meta(m) => {
                    if !self.metas.iter().any(|(n, v)| *n == name && *v == m) {
                        dict(core)?.set_item(&name, meta_out(py, &m, As::Python)?)?;
                    }
                    continue;
                }
                other => {
                    let t = take(&name);
                    put(core, &name, other, (&self.held, &shared), t)?;
                    continue;
                }
            };
            sync_layout(dict(core)?, &name, &image.meta)?;
            let changed_affine = self
                .affines
                .iter()
                .find(|(n, _)| *n == name)
                .is_none_or(|(_, a)| a != image.affine());
            if !changed_affine && image.data().is_borrowed() {
                if let Some(at) = self.sources.iter().position(|s| s.name == name) {
                    kept.images.push((self.sources.swap_remove(at), image));
                }
                continue;
            }
            let affine = *image.affine();
            let data = image.into_data();
            let py_image = dict(core)?
                .get_item(&name)?
                .ok_or_else(|| pyo3::exceptions::PyKeyError::new_err(name.clone()))?;
            if let Some(m) = take(&name) {
                adopt(&py_image, m)?;
            } else if !data.is_borrowed() {
                py_image.call_method1("set_data", (from_array(py, data)?,))?;
            }
            if changed_affine {
                py_image.setattr("affine", affine_array(py, &affine)?)?;
            }
        }
        reorder(dict(core)?, &order)?;
        if !history.is_empty() {
            let list = target
                .getattr("applied_transforms")?
                .cast_into::<PyList>()?;
            for (entry, owner) in history.iter().zip(owners) {
                list.append(record(*owner, entry)?)?;
            }
        }
        core.get().set_draws(draws);
        if sync {
            target.call_method0("update_attributes")?;
        }
        kept.held = self.held;
        Ok(kept)
    }
}
