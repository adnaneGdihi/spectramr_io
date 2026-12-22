//! The collate's alias groups: which declared links (`collate::links`) a batch honours, and the
//! one stack each group's `data` shares.

use super::super::super::super::collate::links;
use super::super::super::super::sample::subject::Subject;
use super::super::super::plane::err;
use super::super::subject::SubjectCore;
use super::super::tensor::torch;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashMap;

/// How a tensor is read: address, shape, strides, dtype, requires grad, lazy conj and neg.
type Reads = (usize, Vec<usize>, Vec<isize>, String, bool, bool, bool);

fn reads(t: &Bound<'_, PyAny>) -> PyResult<Reads> {
    Ok((
        t.call_method0("data_ptr")?.extract()?,
        t.getattr("shape")?.extract()?,
        t.call_method0("stride")?.extract()?,
        t.getattr("dtype")?.str()?.extract()?,
        t.getattr("requires_grad")?.is_truthy()?,
        t.call_method0("is_conj")?.is_truthy()?,
        t.call_method0("is_neg")?.is_truthy()?,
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
pub(super) struct Aliases<'py> {
    root: HashMap<String, (String, bool)>,
    stacked: HashMap<String, (String, Bound<'py, PyAny>)>,
}

impl<'py> Aliases<'py> {
    pub(super) fn of(
        subjects: &[Bound<'py, PyAny>],
        lifted: Option<&[&Subject<'static>]>,
    ) -> PyResult<Self> {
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
    pub(super) fn data(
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
