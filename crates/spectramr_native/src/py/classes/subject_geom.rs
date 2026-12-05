//! The subject's consistency checks and its copy, used by `SubjectCore`.
//!
//! `consistent` is the owner's `check_consistent_attribute`: every image's attribute against the
//! first's with `np.allclose(rtol, atol)` (numeric tuples and affines are compared here, in the
//! same formula), or by equality for non-numeric values (orientation codes); a mismatch raises
//! RuntimeError naming the attribute and the two values.

use super::image::{ImageCore, affine_of};
use super::subject::{SubjectCore, dict};
use super::subject_items::images;
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The value as numbers when it is a numeric tuple or a 4x4 array.
fn numbers(v: &Bound<'_, PyAny>) -> Option<Vec<f64>> {
    if let Ok(t) = v.extract::<Vec<f64>>() {
        return Some(t);
    }
    affine_of(v)
        .ok()
        .map(|a| a.iter().flatten().copied().collect())
}

fn close(a: &[f64], b: &[f64], rtol: f64, atol: f64) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(&x, &y)| (x - y).abs() <= atol + rtol * y.abs())
}

fn same(a: &Bound<'_, PyAny>, b: &Bound<'_, PyAny>, rtol: f64, atol: f64) -> PyResult<bool> {
    if let (Some(x), Some(y)) = (numbers(a), numbers(b)) {
        return Ok(close(&x, &y, rtol, atol));
    }
    let np = a.py().import("numpy")?;
    match np.call_method1("allclose", (a, b, rtol, atol)) {
        Ok(r) => r.is_truthy(),
        Err(e) if e.is_instance_of::<pyo3::exceptions::PyTypeError>(a.py()) => a.eq(b),
        Err(e) => Err(e),
    }
}

pub fn consistent(
    slf: &Bound<'_, SubjectCore>,
    attribute: &str,
    rtol: f64,
    atol: f64,
) -> PyResult<()> {
    let imgs = images(slf, false, None, None)?;
    let Some((first_name, first_image)) = imgs.first() else {
        return Ok(());
    };
    let first = first_image.getattr(attribute)?;
    for (name, image) in &imgs[1..] {
        let value = image.getattr(attribute)?;
        if !same(&value, &first, rtol, atol)? {
            let shown = PyDict::new(slf.py());
            shown.set_item(first_name, &first)?;
            shown.set_item(name, &value)?;
            let text = slf
                .py()
                .import("pprint")?
                .call_method1("pformat", (shown,))?;
            return Err(PyRuntimeError::new_err(format!(
                "More than one value for \"{attribute}\" found:\n{text}"
            )));
        }
    }
    Ok(())
}

/// A new subject of the same class: images through `_plane_clone(deep)`, other values and the
/// attributes deep-copied through one memo (so attribute mirrors stay the same objects).
pub fn copy<'py>(
    slf: &Bound<'py, SubjectCore>,
    deep: bool,
    memo: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let py = slf.py();
    let copier = py.import("copy")?;
    let memo = match memo {
        Some(m) => m.clone(),
        None => PyDict::new(py).into_any(),
    };
    let cls = slf.get_type();
    let new = cls
        .call_method1("__new__", (&cls,))?
        .cast_into::<SubjectCore>()?;
    let dst = dict(&new)?;
    for (k, v) in dict(slf)?.iter() {
        let value = if v.is_instance_of::<ImageCore>() {
            let c = v.call_method1("_plane_clone", (deep, &memo))?;
            memo.set_item(v.as_ptr() as usize, &c)?;
            c
        } else {
            copier.call_method1("deepcopy", (&v, &memo))?
        };
        dst.set_item(k, value)?;
    }
    let attrs = copier.call_method1("deepcopy", (slf.getattr("__dict__")?, &memo))?;
    new.getattr("__dict__")?.call_method1("update", (attrs,))?;
    new.get().set_draws(slf.get().draws());
    Ok(new.into_any())
}
