//! What a stage changed beyond data and affine: whether it did ([`Lifted::only_images`]), and the
//! write-back of an image's `complex_layout` and the subject's key order. Peak memory: the key list.

use super::super::super::sample::subject::{Entry, Meta};
use super::lift::Lifted;
use pyo3::prelude::*;
use pyo3::types::PyDict;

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
    match meta.iter().find(|(k, _)| k == "complex_layout") {
        Some((_, Meta::Str(t))) => d.set_item("complex_layout", t)?,
        _ if d.contains("complex_layout")? => d.del_item("complex_layout")?,
        _ => {}
    }
    Ok(())
}

/// The dict's keys in the subject's order where a stage moved one (`Subject::reinsert`).
pub(super) fn reorder(d: &Bound<'_, PyDict>, order: &[String]) -> PyResult<()> {
    let now: Vec<String> = d.keys().extract()?;
    let ours: Vec<&String> = now.iter().filter(|k| order.contains(k)).collect();
    if ours.iter().copied().eq(order.iter()) {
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
    /// so that `work` still has every other value of the sample.
    pub fn only_images(&self, work: &Bound<'_, PyAny>) -> PyResult<bool> {
        let (images, arrays, metas) = (&self.affines, &self.arrays, &self.metas);
        let entries = self.subject.entries();
        if self.subject.wants_sync() || entries.len() != images.len() + arrays.len() + metas.len() {
            return Ok(false);
        }
        let work = work.cast::<PyDict>()?;
        for (name, entry) in entries {
            let same = match entry {
                Entry::Image(i) => {
                    images.iter().any(|(n, _)| n == name)
                        && i.meta.iter().any(|(k, _)| k == "path")
                        && layout_of(work, name)? == layout_in(&i.meta)
                }
                Entry::Array { data, .. } => data.is_borrowed() && arrays.contains(name),
                Entry::Meta(m) => metas.iter().any(|(n, v)| n == name && v == m),
            };
            if !same {
                return Ok(false);
            }
        }
        let now: Vec<String> = work.keys().extract()?;
        let ours = now.iter().filter(|k| entries.iter().any(|(n, _)| n == *k));
        Ok(ours.eq(entries.iter().map(|(n, _)| n)))
    }
}

/// The `complex_layout` text of image `name`; a value that is not text is never lifted.
fn layout_of(work: &Bound<'_, PyDict>, name: &str) -> PyResult<Option<String>> {
    let Some(image) = work.get_item(name)? else {
        return Ok(None);
    };
    let layout = image.cast::<PyDict>()?.get_item("complex_layout")?;
    Ok(layout.and_then(|t| t.extract().ok()))
}

fn layout_in(meta: &[(String, Meta)]) -> Option<String> {
    meta.iter().find_map(|(k, v)| match v {
        Meta::Str(t) if k == "complex_layout" => Some(t.clone()),
        _ => None,
    })
}
