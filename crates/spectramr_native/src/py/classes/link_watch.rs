//! The in-place-write watch on a dataset item's links. A link (`name` serves the image `of`
//! again, `datasets::item::Link`) hands both keys one torch tensor, so an in-place op through
//! either key writes both. The item build records each link's tensor (address and torch
//! `_version`); the collate and the transform entry raise when a key still holding that tensor
//! shows a newer version. Detection only: the write has happened, the run stops before it trains
//! on it. A key given a new tensor (an out-of-place op) is no longer watched. Integer reads only;
//! the watch travels with the subject's copies and, as its links, not with pickles.

use super::image::ImageCore;
use super::subject::{SubjectCore, dict};
use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// One watched link: `(name, of, data_ptr, version)` of the tensor both keys held at build.
pub type Watches = Vec<(String, String, usize, i64)>;

/// A key's tensor read as `(data_ptr, _version)`, or `None` when it holds no torch tensor.
fn read(s: &Bound<'_, SubjectCore>, key: &str) -> PyResult<Option<(usize, i64)>> {
    let Some(v) = dict(s)?.get_item(key)? else {
        return Ok(None);
    };
    if !v.is_instance_of::<ImageCore>() {
        return Ok(None);
    }
    let Some(t) = v.cast::<PyDict>()?.get_item("data")? else {
        return Ok(None);
    };
    let Ok(version) = t.getattr("_version") else {
        return Ok(None);
    };
    Ok(Some((
        t.call_method0("data_ptr")?.extract()?,
        version.extract()?,
    )))
}

/// Whether a key now reading `now` still holds the watched tensor and that tensor was written.
fn written(ptr: usize, version: i64, now: Option<(usize, i64)>) -> bool {
    now.is_some_and(|(p, v)| p == ptr && v != version)
}

/// The error for a write to the tensor at `ptr`, naming every key the item serves over it (a
/// shared tensor bumps one version for all of them, so which key wrote is not knowable).
fn message(watches: &Watches, ptr: usize) -> String {
    let group: Vec<_> = watches.iter().filter(|w| w.2 == ptr).collect();
    let mut keys: Vec<&str> = Vec::new();
    for (n, o, _, _) in &group {
        for k in [o.as_str(), n.as_str()] {
            if !keys.contains(&k) {
                keys.push(k);
            }
        }
    }
    let quoted = |v: Vec<String>| v.join(", ");
    let keys = quoted(keys.iter().map(|k| format!("{k:?}")).collect());
    let links = quoted(
        group
            .iter()
            .map(|(n, o, _, _)| format!("{n:?} -> {o:?}"))
            .collect(),
    );
    format!(
        "an in-place op wrote a key that shares its tensor with another: the dataset item serves \
         {keys} over one tensor (links {links}), so the write changed all of them; make that op \
         out-of-place"
    )
}

/// Record the tensor of every declared link of `s` (called once, at the item build).
pub fn record(s: &Bound<'_, PyAny>) -> PyResult<()> {
    let s = s.cast::<SubjectCore>()?;
    let mut out = Watches::new();
    for (name, of) in s.get().links() {
        if let Some((ptr, version)) = read(s, &of)? {
            out.push((name, of, ptr, version));
        }
    }
    s.get().put_watches(out);
    Ok(())
}

/// Raise when a watched link's tensor was written in place since the item build.
pub fn check(s: &Bound<'_, PyAny>) -> PyResult<()> {
    let Ok(s) = s.cast::<SubjectCore>() else {
        return Ok(());
    };
    let watches = s.get().watches();
    for (name, of, ptr, version) in &watches {
        for key in [name, of] {
            if written(*ptr, *version, read(s, key)?) {
                return Err(PyRuntimeError::new_err(message(&watches, *ptr)));
            }
        }
    }
    Ok(())
}

/// The check over a batch's samples, for collates written in Python.
#[pyfunction]
fn plane_check_links(samples: Vec<Bound<'_, PyAny>>) -> PyResult<()> {
    samples.iter().try_for_each(check)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_check_links, m)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_newer_version_of_the_watched_tensor_is_a_write() {
        assert!(written(0x10, 3, Some((0x10, 4))));
        assert!(!written(0x10, 3, Some((0x10, 3))));
    }

    #[test]
    fn a_key_holding_another_tensor_or_none_is_not_watched() {
        assert!(!written(0x10, 3, Some((0x20, 9))));
        assert!(!written(0x10, 3, None));
    }

    fn w(n: &str, o: &str, ptr: usize) -> (String, String, usize, i64) {
        (n.into(), o.into(), ptr, 0)
    }

    #[test]
    fn the_message_names_every_key_over_the_written_tensor_and_the_fix() {
        let ws = vec![
            w("input", "kspace", 1),
            w("other", "x", 2),
            w("target", "kspace", 1),
        ];
        let m = message(&ws, 1);
        assert!(
            m.contains("serves \"kspace\", \"input\", \"target\" over one tensor"),
            "{m}"
        );
        assert!(
            m.contains("\"input\" -> \"kspace\", \"target\" -> \"kspace\""),
            "{m}"
        );
        assert!(!m.contains("\"other\""), "{m}");
        assert!(m.ends_with("make that op out-of-place"), "{m}");
    }
}
