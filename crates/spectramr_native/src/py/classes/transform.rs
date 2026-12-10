//! `TransformCore`: the call protocol of the plane's `Transform` (`data/volumes/transform.py`),
//! which Python subclasses extend by overriding `apply_transform`.
//!
//! `__call__(data)`: probability (a stream draw only when `0 < p < 1`), input parsing (a Subject,
//! an Image, a 4-D tensor or numpy array; the result is returned as the same kind), `keep`, the
//! copy, `apply_transform`, the history entry and the 4-D check, in the owner's order.
//! Copy policy (observably the owner's: with `copy=True` the input is never modified and the
//! output shares no buffer with it): a transform whose `apply_transform` is a native stock
//! operation (`_plane_native_apply`) gets a copy-on-write copy, since it only ever replaces data
//! with new buffers; any other `apply_transform` gets a deep copy. Composites run their members
//! "owned" (`_plane_call_owned`): no copy of their own, copy-on-write images materialised before
//! Python code sees them. Images still shared at the end of a call are materialised then. A
//! dataset's fresh item (`_plane_call_fresh`) gets one copy-on-write copy and the owned call.

use super::chain;
use super::image::ImageCore;
use super::link_watch;
use super::subject::SubjectCore;
use super::tensor::torch;
use numpy::PyUntypedArray;
use pyo3::exceptions::{PyAssertionError, PyTypeError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};

#[pyclass(name = "TransformCore", module = "spectramr_native", subclass, frozen)]
pub struct TransformCore;

enum Kind {
    Subject,
    Image,
    Tensor,
    Array,
    Other,
}

/// The input as a subject, and what to hand back.
fn parse<'py>(
    slf: &Bound<'py, TransformCore>,
    data: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Kind)> {
    let py = slf.py();
    if data.is_instance_of::<SubjectCore>() {
        return Ok((data.clone(), Kind::Subject));
    }
    let plane = py.import("spectramr.data.plane")?;
    let wrap = |image: Bound<'py, PyAny>| -> PyResult<Bound<'py, PyAny>> {
        let kw = PyDict::new(py);
        kw.set_item("image", image)?;
        plane.getattr("Subject")?.call((), Some(&kw))
    };
    if data.is_instance_of::<ImageCore>() {
        return Ok((wrap(data.clone())?, Kind::Image));
    }
    let tensor_kind = if data.is_instance(&torch(py)?.getattr("Tensor")?)? {
        Some(Kind::Tensor)
    } else if data.cast::<PyUntypedArray>().is_ok() {
        Some(Kind::Array)
    } else {
        None
    };
    match tensor_kind {
        Some(kind) => {
            let kw = PyDict::new(py);
            kw.set_item("tensor", data)?;
            Ok((
                wrap(plane.getattr("ScalarImage")?.call((), Some(&kw))?)?,
                kind,
            ))
        }
        None if slf.getattr("parse_input")?.is_truthy()? => Err(PyTypeError::new_err(format!(
            "{} takes a Subject, an Image, a tensor or a numpy array, not {}",
            slf.getattr("name")?,
            data.get_type().name()?
        ))),
        None => Ok((data.clone(), Kind::Other)),
    }
}

fn is_native(slf: &Bound<'_, TransformCore>) -> PyResult<bool> {
    let cls = slf.get_type();
    Ok(match cls.getattr("_plane_native_apply") {
        Ok(native) => cls.getattr("apply_transform")?.is(&native),
        Err(_) => false,
    })
}

fn call<'py>(
    slf: &Bound<'py, TransformCore>,
    data: &Bound<'py, PyAny>,
    owned: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let p: f64 = slf.getattr("probability")?.extract()?;
    if p <= 0.0 {
        return Ok(data.clone());
    }
    let (subject, kind) = parse(slf, data)?;
    link_watch::check(&subject)?;
    if let Ok(core) = subject.cast::<SubjectCore>()
        && let Some((plan, node)) = chain::plan_of(slf.as_any())?
    {
        if p < 1.0 && !chain::gate_passes(slf.as_any(), core)? {
            return Ok(data.clone());
        }
        // `Crop` copies its patch itself (`_copy_patch`) and runs with the base copy off.
        let copy_patch = slf
            .getattr("_copy_patch")
            .is_ok_and(|v| v.is_truthy().unwrap_or(false));
        let copied = !owned && (copy_patch || slf.getattr("copy")?.is_truthy()?);
        let work = if copied {
            subject.call_method1("_plane_copy", (false,))?
        } else {
            subject
        };
        let out = chain::run(&plan, &node, &work, true)?;
        if copied {
            out.call_method0("_plane_materialize")?;
        }
        return give_back(out, kind);
    }
    if p < 1.0 {
        let u: f64 = slf
            .call_method1("_plane_draw_probability", (&subject,))?
            .extract()?;
        if u > p {
            return Ok(data.clone());
        }
    }
    let is_subject = subject.is_instance_of::<SubjectCore>();
    let keep = slf.getattr("keep")?;
    let kept = PyDict::new(slf.py());
    if !keep.is_none() {
        let copier = slf.py().import("copy")?;
        for (name, new_name) in keep.cast::<PyDict>()?.iter() {
            let image = subject.call_method1("get_image", (name,))?;
            kept.set_item(new_name, copier.call_method1("deepcopy", (image,))?)?;
        }
    }
    let native = is_native(slf)?;
    let copied = is_subject && !owned && slf.getattr("copy")?.is_truthy()?;
    let work = if copied {
        subject.call_method1("_plane_copy", (!native,))?
    } else {
        if is_subject && owned && !native {
            subject.call_method0("_plane_materialize")?;
        }
        subject
    };
    let transformed = slf.call_method1("apply_transform", (work,))?;
    for (name, image) in kept.iter() {
        transformed.call_method1("add_image", (image, name))?;
    }
    let parse_input = slf.getattr("parse_input")?.is_truthy()?;
    if parse_input && transformed.is_instance_of::<SubjectCore>() {
        if slf.getattr("_plane_records_history")?.is_truthy()? {
            let args = slf.call_method0("_get_reproducing_arguments")?;
            transformed.call_method1("add_transform", (slf, args))?;
        }
        for image in transformed
            .call_method1("get_images", (false,))?
            .try_iter()?
        {
            let ndim: usize = image?.getattr("data")?.getattr("ndim")?.extract()?;
            if ndim != 4 {
                return Err(PyAssertionError::new_err(format!(
                    "Output of {} is {ndim}D",
                    slf.getattr("name")?
                )));
            }
        }
    }
    if copied && transformed.is_instance_of::<SubjectCore>() {
        transformed.call_method0("_plane_materialize")?;
    }
    give_back(transformed, kind)
}

/// The transformed subject as the kind of input the call was given.
fn give_back(transformed: Bound<'_, PyAny>, kind: Kind) -> PyResult<Bound<'_, PyAny>> {
    match kind {
        Kind::Subject | Kind::Other => Ok(transformed),
        Kind::Image => transformed.get_item("image"),
        Kind::Tensor => transformed.get_item("image")?.getattr("data"),
        Kind::Array => transformed
            .get_item("image")?
            .getattr("data")?
            .call_method0("numpy"),
    }
}

#[pymethods]
impl TransformCore {
    #[new]
    #[pyo3(signature = (*_args, **_kwargs))]
    fn new(_args: &Bound<'_, PyTuple>, _kwargs: Option<&Bound<'_, PyDict>>) -> Self {
        TransformCore
    }

    fn __call__<'py>(
        slf: &Bound<'py, Self>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        call(slf, data, false)
    }

    /// The call inside a composite that already owns `data`: no copy of its own.
    fn _plane_call_owned<'py>(
        slf: &Bound<'py, Self>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        call(slf, data, true)
    }

    /// The call on an item its dataset just built and nobody else holds: one copy-on-write copy
    /// splits the item's aliases, then the owned call; nothing is materialised afterwards, so
    /// entries no stage replaced keep sharing one buffer.
    fn _plane_call_fresh<'py>(
        slf: &Bound<'py, Self>,
        data: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if data.is_instance_of::<SubjectCore>() && slf.getattr("copy")?.is_truthy()? {
            let work = data.call_method1("_plane_copy", (false,))?;
            return call(slf, &work, true);
        }
        slf.call1((data,))
    }
}
