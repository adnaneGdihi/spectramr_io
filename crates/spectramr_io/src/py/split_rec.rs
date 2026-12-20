//! A Python split record as a `splits::record::Rec`: a path, a mapping or an attribute object,
//! read the way the Python owners read them (`.get(key)` for a mapping, `getattr(key, None)`
//! otherwise; a field counts when it is truthy, and is its `str()`).

use super::super::splits::identity::KEY_NAMES;
use super::super::splits::record::Rec;
use pyo3::exceptions::PyAttributeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PyString};

const HINT_KEYS: [&str; 5] = [
    "primary_path",
    "relative_path",
    "path",
    "subject_id",
    "synthetic_seed",
];
const REPR_CHARS: usize = 200;

fn field<'py>(
    obj: &Bound<'py, PyAny>,
    is_map: bool,
    key: &str,
) -> PyResult<Option<Bound<'py, PyAny>>> {
    if is_map {
        return Ok(Some(obj.call_method1("get", (key,))?).filter(|v| !v.is_none()));
    }
    match obj.getattr(key) {
        Ok(v) => Ok(Some(v).filter(|v| !v.is_none())),
        Err(e) if e.is_instance_of::<PyAttributeError>(obj.py()) => Ok(None),
        Err(e) => Err(e),
    }
}

fn text(v: &Bound<'_, PyAny>) -> PyResult<String> {
    v.str()?.extract()
}

/// `f"{record!r:.200}"`.
fn repr_head(obj: &Bound<'_, PyAny>) -> PyResult<String> {
    Ok(obj
        .repr()?
        .extract::<String>()?
        .chars()
        .take(REPR_CHARS)
        .collect())
}

/// `file_identity._describe`.
fn describe(obj: &Bound<'_, PyAny>, is_map: bool) -> PyResult<String> {
    if is_map {
        let hints = PyDict::new(obj.py());
        for k in HINT_KEYS {
            if let Some(v) = field(obj, true, k)? {
                hints.set_item(k, v)?;
            }
        }
        if !hints.is_empty() {
            return Ok(hints.repr()?.extract()?);
        }
    }
    repr_head(obj)
}

/// The record behind `obj`; see the module docs.
pub fn rec_of(obj: &Bound<'_, PyAny>) -> PyResult<Rec> {
    let mut rec = Rec::default();
    if obj.is_instance_of::<PyString>() || obj.hasattr("__fspath__")? {
        rec.bare = Some(text(obj)?);
        rec.no_file_id = Some(repr_head(obj)?);
        return Ok(rec);
    }
    let is_map = obj.cast::<PyMapping>().is_ok();
    for (slot, key) in KEY_NAMES[..rec.vals.len()].iter().enumerate() {
        if let Some(v) = field(obj, is_map, key)?.filter(|v| v.is_truthy().unwrap_or(false)) {
            rec.vals[slot] = Some(text(&v)?);
        }
    }
    if is_map && let Some(seed) = field(obj, true, "synthetic_seed")? {
        rec.seed = Some(text(&seed)?);
    }
    if !obj.is_instance_of::<PyDict>() {
        rec.name_src = Some(text(obj)?);
    }
    rec.file_id = field(obj, is_map, "file_id")?
        .map(|v| text(&v))
        .transpose()?;
    rec.file_id = rec.file_id.filter(|s| !s.is_empty());
    if rec.file_id.is_none() {
        rec.no_file_id = Some(describe(obj, is_map)?);
    }
    if rec.seed.is_none() && rec.vals.iter().all(Option::is_none) {
        rec.no_identity = Some(repr_head(obj)?);
    }
    Ok(rec)
}

/// Every record of an iterable.
pub fn recs_of(records: &Bound<'_, PyAny>) -> PyResult<Vec<Rec>> {
    records.try_iter()?.map(|r| rec_of(&r?)).collect()
}
