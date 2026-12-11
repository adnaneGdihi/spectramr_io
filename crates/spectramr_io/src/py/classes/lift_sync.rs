//! Write-back of what a stage changed beyond data and affine: an image's `complex_layout` and the
//! subject's key order. Peak memory: the key list.

use super::super::super::sample::subject::Meta;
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
