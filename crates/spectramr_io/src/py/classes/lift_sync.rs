//! What a stage changed beyond data and affine: the rules that tell it ([`is_lifted`], shared by the
//! hand-back and [`Lifted::only_images`]), and the write-back of an image's `complex_layout` and the
//! subject's key order. Peak memory: nothing that grows with the data.

use super::super::super::core::geometry::Affine;
use super::super::super::sample::subject::{Entry, Meta};
use super::lift::Lifted;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString};

/// Whether `entry` is still the one lifted under `name`. An image counts whatever its data and
/// affine are now: it keeps the `path` the lift gave it, which one a stage built does not have.
pub(super) fn is_lifted(
    name: &str,
    entry: &Entry<'_>,
    images: &[(String, Affine)],
    arrays: &[String],
    metas: &[(String, Meta)],
) -> bool {
    match entry {
        Entry::Image(i) => {
            images.iter().any(|(n, _)| n == name) && i.meta.iter().any(|(k, _)| k == "path")
        }
        Entry::Array { data, .. } => data.is_borrowed() && arrays.iter().any(|n| n == name),
        Entry::Meta(m) => metas.iter().any(|(n, v)| n == name && v == m),
    }
}

/// A stage's `complex_layout`, where it is not what the image's dict holds.
enum Layout<'a> {
    Same,
    Set(&'a str),
    Clear,
}

fn layout<'a>(image: &Bound<'_, PyDict>, meta: &'a [(String, Meta)]) -> PyResult<Layout<'a>> {
    let now = image.get_item("complex_layout")?;
    let text = meta.iter().find_map(|(k, v)| match v {
        Meta::Str(t) if k == "complex_layout" => Some(t.as_str()),
        _ => None,
    });
    Ok(match (text, now) {
        (None, None) => Layout::Same,
        (None, Some(_)) => Layout::Clear,
        (Some(t), Some(v)) if v.eq(t)? => Layout::Same,
        (Some(t), _) => Layout::Set(t),
    })
}

/// A stage's `complex_layout` (set or cleared) onto the Python image's dict.
pub(super) fn sync_layout(
    core: &Bound<'_, PyDict>,
    name: &str,
    meta: &[(String, Meta)],
) -> PyResult<()> {
    let Some(img) = core.get_item(name)? else {
        return Ok(());
    };
    let d = img.cast::<PyDict>()?;
    match layout(d, meta)? {
        Layout::Same => Ok(()),
        Layout::Set(t) => d.set_item("complex_layout", t),
        Layout::Clear => d.del_item("complex_layout"),
    }
}

/// Whether the dict holds exactly the keys `order` names, in that order, beside its others.
fn in_order<'a>(
    d: &Bound<'_, PyDict>,
    mut order: impl Iterator<Item = &'a str> + Clone,
) -> PyResult<bool> {
    let names = order.clone();
    for key in d.keys() {
        let key = key.cast::<PyString>()?.to_str()?;
        if names.clone().any(|n| n == key) && order.next() != Some(key) {
            return Ok(false);
        }
    }
    Ok(order.next().is_none())
}

/// The dict's keys in the subject's order where a stage moved one (`Subject::reinsert`).
pub(super) fn reorder(d: &Bound<'_, PyDict>, order: &[String]) -> PyResult<()> {
    if in_order(d, order.iter().map(String::as_str))? {
        return Ok(());
    }
    for name in order {
        if let Some(v) = d.get_item(name)? {
            d.del_item(name)?;
            d.set_item(name, v)?;
        }
    }
    Ok(())
}

impl Lifted {
    /// Whether the stages changed nothing but the data and affine of images `work` already holds,
    /// so that `work` still has every other value of the sample. An attribute sync
    /// (`request_sync`) does not count: a batch is built from the entries alone.
    pub fn only_images(&self, work: &Bound<'_, PyAny>) -> PyResult<bool> {
        let (images, arrays, metas) = (&self.affines, &self.arrays, &self.metas);
        let entries = self.subject.entries();
        if entries.len() != images.len() + arrays.len() + metas.len() {
            return Ok(false);
        }
        let work = work.cast::<PyDict>()?;
        for (name, entry) in entries {
            if !is_lifted(name, entry, images, arrays, metas) {
                return Ok(false);
            }
            if let (Entry::Image(i), Some(image)) = (entry, work.get_item(name)?)
                && !matches!(layout(image.cast()?, &i.meta)?, Layout::Same)
            {
                return Ok(false);
            }
        }
        in_order(work, entries.iter().map(|(n, _)| n.as_str()))
    }
}
