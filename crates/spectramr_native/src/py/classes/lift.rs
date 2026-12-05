//! The hand-over between a Python `SubjectCore` and the stages' `sample::Subject`, both ways
//! without copying voxels.
//!
//! Lift: each image's tensor is read where it lies (`tensor::readable`: CPU, no autograd,
//! contiguous) and viewed as a borrowed `Array`; [`Lifted`] holds a strong reference to every
//! tensor it views, so the views stay valid while the stages run with the GIL released. Scalar
//! images are the `ScalarImage` instances (the plane's `intensity_only` rule); an image's
//! `path` text rides in its metadata for the stages' error messages. Metadata entries are not
//! lifted: no stage reads them.
//! Hand back: an image whose array a stage replaced gets it as a tensor over the moved `Vec`
//! (`tensor::from_array`, no copy) through `set_data`, as the Python operations did; an affine
//! that changed is set; each history entry becomes `(name, arguments)` through its node's
//! template; the draw counter is written back. Peak memory: the stage outputs, nothing else.

use super::super::super::core::geometry::Affine;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Stage as Record, Subject};
use super::super::super::sample::{Domain, Image, Kind};
use super::super::plane::{err, torch_dtype};
use super::image::{ImageCore, affine_of};
use super::subject::{SubjectCore, dict};
use super::subject_items::SCALAR;
use super::tensor::{from_array, readable, view};
use numpy::PyArrayMethods;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

pub struct Lifted {
    pub subject: Subject<'static>,
    /// The tensors the borrowed arrays view, alive as long as the subject.
    held: Vec<Py<PyAny>>,
    /// Each lifted image's name and input affine (to tell which affines a stage changed).
    affines: Vec<(String, Affine)>,
    /// Each lifted image's sources, for a re-lift after a Python step (`Kept`).
    sources: Vec<Source>,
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
    held: Vec<Py<PyAny>>,
}

/// `t` (a tensor) as a borrowed array whose memory `held` keeps alive.
pub fn borrow_tensor(
    t: &Bound<'_, PyAny>,
    what: &str,
    held: &mut Vec<Py<PyAny>>,
) -> PyResult<Array<'static>> {
    let t = readable(t, what)?;
    let v = view(&t)?;
    let name = t.getattr("dtype")?.str()?.to_string();
    let dt = torch_dtype(&name)
        .ok_or_else(|| PyTypeError::new_err(format!("{what}: the plane holds no {name}")))?;
    // SAFETY: `t` goes into `held`, which the caller keeps for as long as the array lives, and
    // nothing resizes a tensor's storage while a stage reads it.
    let bytes: &'static [u8] = unsafe { std::slice::from_raw_parts(v.ptr as *const u8, v.nbytes) };
    let bytes = if v.nbytes == 0 { &[][..] } else { bytes };
    let a = Array::view_bytes(dt, &v.shape, bytes).map_err(err)?;
    held.push(t.unbind());
    Ok(a)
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
            .ok_or_else(|| PyTypeError::new_err("spectramr.data.plane is not imported"))?
            .bind(py);
        let core = subject.cast::<SubjectCore>()?;
        let mut held = std::mem::take(&mut kept.held);
        let (mut entries, mut affines, mut sources) = (Vec::new(), Vec::new(), Vec::new());
        for (k, v) in dict(core)?.iter() {
            if !v.is_instance_of::<ImageCore>() {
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
            let data_obj = held
                .last()
                .expect("borrow_tensor holds what it read")
                .bind(py)
                .clone();
            let layout = Layout::of(&data_obj)?;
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
        let (entries, history) = self.subject.into_parts();
        let mut kept = Kept::default();
        for (name, entry) in entries {
            let Entry::Image(image) = entry else { continue };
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
            if !data.is_borrowed() {
                py_image.call_method1("set_data", (from_array(py, data)?,))?;
            }
            if changed_affine {
                py_image.setattr("affine", affine_array(py, &affine)?)?;
            }
        }
        if !history.is_empty() {
            let list = target
                .getattr("applied_transforms")?
                .cast_into::<PyList>()?;
            for (entry, owner) in history.iter().zip(owners) {
                list.append(record(*owner, entry)?)?;
            }
        }
        core.get().set_draws(draws);
        kept.held = self.held;
        Ok(kept)
    }
}

pub fn affine_array<'py>(py: Python<'py>, a: &Affine) -> PyResult<Bound<'py, PyAny>> {
    let rows: Vec<Vec<f64>> = a.iter().map(|r| r.to_vec()).collect();
    Ok(numpy::PyArray2::from_vec2(py, &rows)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?
        .into_any())
}

/// A history value as the Python object a transform's constructor takes back.
pub fn meta_object<'py>(py: Python<'py>, m: &Meta) -> PyResult<Bound<'py, PyAny>> {
    Ok(match m {
        Meta::Int(v) => v.into_pyobject(py)?.into_any(),
        Meta::Float(v) => v.into_pyobject(py)?.into_any(),
        Meta::Str(v) => v.into_pyobject(py)?.into_any(),
        Meta::Bool(v) => pyo3::types::PyBool::new(py, *v).to_owned().into_any(),
        Meta::None => py.None().into_bound(py),
        Meta::List(v) => PyList::new(
            py,
            v.iter()
                .map(|x| meta_object(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Meta::Tuple(v) => PyTuple::new(
            py,
            v.iter()
                .map(|x| meta_object(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Meta::Floats { shape, values, f32 } => {
            if *f32 {
                let v: Vec<f32> = values.iter().map(|&x| x as f32).collect();
                numpy::PyArray1::from_vec(py, v)
                    .reshape(shape.clone())?
                    .into_any()
            } else {
                numpy::PyArray1::from_vec(py, values.clone())
                    .reshape(shape.clone())?
                    .into_any()
            }
        }
        Meta::Map(v) => {
            let d = PyDict::new(py);
            for (k, x) in v {
                d.set_item(k, meta_object(py, x)?)?;
            }
            d.into_any()
        }
    })
}
