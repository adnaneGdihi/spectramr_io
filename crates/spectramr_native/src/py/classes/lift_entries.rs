//! The entries of a subject that are not images, both ways, and the images a stage adds.
//!
//! Lift: a torch tensor entry becomes an `Entry::Array` over its memory (`borrow_tensor`; a bool
//! tensor as its bytes, flagged). Other values are not lifted. Hand back, for the entries a stage
//! changed: a new or replaced tensor is set on the subject's dict, an entry the stage removed is
//! deleted, and a new image becomes a `ScalarImage` or `LabelMap(tensor=..., affine=...)`. An
//! output still borrowing a lifted tensor's memory is that tensor (no copy), so an added image
//! aliasing another's data shares its tensor, as the owner's `ScalarImage(tensor=x.data)` does;
//! over a copy-on-write image's tensor it is marked `shared` too, so the call's copy gives it its
//! own buffer. Peak memory: none beyond the stage outputs.

use super::super::super::core::dtype::DType;
use super::super::super::core::geometry::Affine;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::Entry;
use super::super::super::sample::subject::Meta;
use super::super::super::sample::{Image, Kind};
use super::super::plane::err;
use super::image::ImageCore;
use super::subject::{SubjectCore, dict};
use super::tensor::{from_array, readable, torch, view};
use numpy::PyArrayMethods;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};

/// A tensor a borrowed array views, with the address, shape and item size it was read at.
pub struct Held {
    pub t: Py<PyAny>,
    pub ptr: usize,
    pub shape: Vec<usize>,
    pub itemsize: usize,
}

/// `t` (a tensor) as a borrowed array whose memory `held` keeps alive.
pub fn borrow_tensor(
    t: &Bound<'_, PyAny>,
    what: &str,
    held: &mut Vec<Held>,
) -> PyResult<Array<'static>> {
    let t = readable(t, what)?;
    let v = view(&t)?;
    let name = t.getattr("dtype")?.str()?.to_string();
    let dt = DType::from_torch_name(&name)
        .ok_or_else(|| PyTypeError::new_err(format!("{what}: the plane holds no {name}")))?;
    // SAFETY: `t` goes into `held`, which the caller keeps for as long as the array lives, and
    // nothing resizes a tensor's storage while a stage reads it.
    let bytes: &'static [u8] = unsafe { v.bytes() };
    let a = Array::view_bytes(dt, &v.shape, bytes).map_err(err)?;
    held.push(Held {
        t: t.unbind(),
        ptr: v.ptr,
        shape: v.shape,
        itemsize: v.itemsize,
    });
    Ok(a)
}

/// `v` as an `Entry::Array` when it is a torch tensor (its memory kept alive by `held`).
pub fn lift_array(v: &Bound<'_, PyAny>, held: &mut Vec<Held>) -> PyResult<Option<Entry<'static>>> {
    let torch = torch(v.py())?;
    if !v.is_instance(&torch.getattr("Tensor")?)? {
        return Ok(None);
    }
    let bool = v.getattr("dtype")?.eq(torch.getattr("bool")?)?;
    let data = borrow_tensor(v, "subject tensor", held)?;
    Ok(Some(Entry::Array { data, bool }))
}

/// `v` as an `Entry::Meta` when it is exactly a `str`, `bool`, `int` (64-bit) or `float`.
pub fn lift_meta(v: &Bound<'_, PyAny>) -> PyResult<Option<Meta>> {
    use pyo3::types::{PyBool, PyFloat, PyInt, PyString};
    Ok(if v.is_exact_instance_of::<PyString>() {
        Some(Meta::Str(v.extract()?))
    } else if v.is_exact_instance_of::<PyBool>() {
        Some(Meta::Bool(v.extract()?))
    } else if v.is_exact_instance_of::<PyInt>() {
        v.extract::<i64>().ok().map(Meta::Int)
    } else if v.is_exact_instance_of::<PyFloat>() {
        Some(Meta::Float(v.extract()?))
    } else {
        None
    })
}

/// The lifted tensor whose memory `a` still borrows, if any.
fn lifted<'py>(
    py: Python<'py>,
    a: &Array<'_>,
    held: &[Held],
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if !a.is_borrowed() || a.nbytes() == 0 {
        return Ok(None);
    }
    let ptr = a.bytes().as_ptr() as usize;
    Ok(held
        .iter()
        .find(|h| h.ptr == ptr && h.shape == a.shape() && h.itemsize == a.itemsize())
        .map(|h| h.t.bind(py).clone()))
}

/// `a` as a tensor: the lifted one it borrows, else a new tensor over its moved buffer.
fn tensor<'py>(
    py: Python<'py>,
    a: Array<'static>,
    bool: bool,
    held: &[Held],
) -> PyResult<Bound<'py, PyAny>> {
    if let Some(t) = lifted(py, &a, held)? {
        return Ok(t);
    }
    let t = from_array(py, a)?;
    if bool {
        return t.call_method1("view", (torch(py)?.getattr("bool")?,));
    }
    Ok(t)
}

/// Write a changed or new non-image entry, or a new image, into `core` under `name`; `shared`
/// holds the data addresses of the lifted images that are still copy-on-write shared.
pub fn put(
    core: &Bound<'_, SubjectCore>,
    name: &str,
    entry: Entry<'static>,
    held: &[Held],
    shared: &[usize],
) -> PyResult<()> {
    let py = core.py();
    let value = match entry {
        Entry::Array { data, bool } => tensor(py, data, bool, held)?,
        Entry::Image(image) => new_image(py, image, held, shared)?,
        Entry::Meta(_) => return Ok(()),
    };
    dict(core)?.set_item(name, value)
}

fn new_image<'py>(
    py: Python<'py>,
    image: Image<'static>,
    held: &[Held],
    shared: &[usize],
) -> PyResult<Bound<'py, PyAny>> {
    let d = image.data();
    let over_shared = d.is_borrowed() && shared.contains(&(d.bytes().as_ptr() as usize));
    let class = match image.kind {
        Kind::Scalar => "ScalarImage",
        Kind::Label => "LabelMap",
    };
    let affine = affine_array(py, image.affine())?;
    let data = tensor(py, image.into_data(), false, held)?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("tensor", data)?;
    kwargs.set_item("affine", affine)?;
    let new = py
        .import("spectramr.data.plane.image")?
        .getattr(class)?
        .call((), Some(&kwargs))?;
    if over_shared {
        new.cast::<ImageCore>()?.get().set_shared(true);
    }
    Ok(new)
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
