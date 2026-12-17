//! Python shims of the list builders: a manifest from file rows or input/target pair rows (dicts
//! of the record columns), built by the same strict record table and digests as `manifest_build`.

use super::super::core::error::Error;
use super::super::core::py_json::Value;
use super::super::manifest::clock::now_utc;
use super::super::manifest::profile::profile_for;
use super::super::manifest::scan::{from_files, from_pairs};
use super::super::manifest::source;
use super::manifest::describe;
use super::plane::err;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyString};
use std::path::Path;

/// A row cell as a JSON value: str, int, float, bool or None.
fn cell(v: &Bound<'_, PyAny>, at: &str) -> PyResult<Value> {
    if v.is_none() {
        Ok(Value::Null)
    } else if let Ok(b) = v.cast::<PyBool>() {
        Ok(Value::Bool(b.is_true()))
    } else if v.is_instance_of::<PyInt>() {
        Ok(Value::Num(
            v.extract::<i128>()? as f64,
            v.str()?.to_string(),
        ))
    } else if v.is_instance_of::<PyFloat>() {
        let x = v.extract::<f64>()?;
        Ok(Value::Num(x, x.to_string()))
    } else if let Ok(s) = v.cast::<PyString>() {
        Ok(Value::Str(s.to_string()))
    } else {
        Err(PyTypeError::new_err(format!(
            "{at}: expected str, int, float, bool or None, got {}",
            v.get_type().name()?
        )))
    }
}

fn row_values(rows: &Bound<'_, PyAny>) -> PyResult<Vec<Value>> {
    rows.try_iter()?
        .enumerate()
        .map(|(i, r)| {
            let d = r?
                .cast_into::<PyDict>()
                .map_err(|_| PyTypeError::new_err(format!("records[{i}]: expected a dict")))?;
            let items = d
                .iter()
                .map(|(k, v)| {
                    let key = k
                        .cast::<PyString>()
                        .map_err(|_| PyTypeError::new_err(format!("records[{i}]: keys are str")))?
                        .to_string();
                    Ok((key.clone(), cell(&v, &format!("records[{i}].{key}"))?))
                })
                .collect::<PyResult<Vec<_>>>()?;
            Ok(Value::Obj(items))
        })
        .collect()
}

type Builder = fn(
    &Path,
    &crate::manifest::profile::Profile,
    Vec<Value>,
    &str,
    bool,
) -> Result<crate::manifest::model::Manifest, Error>;

fn run<'py>(
    py: Python<'py>,
    build: Builder,
    (root, profile, rows): (&str, &str, &Bound<'py, PyAny>),
    (out, created_utc, relocatable): (Option<&str>, Option<&str>, bool),
) -> PyResult<Bound<'py, PyDict>> {
    let rows = row_values(rows)?;
    let (m, digest) = py
        .detach(|| {
            let when = created_utc.map_or_else(now_utc, str::to_owned);
            let m = build(
                Path::new(root),
                profile_for(profile)?,
                rows,
                &when,
                relocatable,
            )?;
            let digest = out.map(|p| source::write(Path::new(p), &m)).transpose()?;
            Ok::<_, Error>((m, digest))
        })
        .map_err(err)?;
    let d = describe(py, &m, true)?;
    if let (Some(digest), Some(p)) = (digest, out) {
        d.set_item("manifest_digest", digest)?;
        d.set_item("path", p)?;
    }
    Ok(d)
}

/// A manifest of the files `rows` name (dicts of record columns: `path`, `subject_id`,
/// `contrast` and the optional ones) under `root`, as dataset profile `profile`. `id` defaults
/// to the path; `size_bytes` and `mtime_ns` are measured. A target column, an unknown key, a
/// duplicate id or a missing file raises. With `out`, writes it and adds `manifest_digest`.
#[pyfunction]
#[pyo3(signature = (root, profile, rows, out=None, created_utc=None, relocatable=false))]
fn manifest_from_files<'py>(
    py: Python<'py>,
    root: &str,
    profile: &str,
    rows: &Bound<'py, PyAny>,
    out: Option<&str>,
    created_utc: Option<&str>,
    relocatable: bool,
) -> PyResult<Bound<'py, PyDict>> {
    run(
        py,
        from_files,
        (root, profile, rows),
        (out, created_utc, relocatable),
    )
}

/// As `manifest_from_files` for input/target pairs: every row also names `target_path`,
/// `target_contrast` and `pairing_status`; a pair whose target is its input raises, and so does
/// a target shared by two rows unless the profile sets `pairing.target_reuse`.
#[pyfunction]
#[pyo3(signature = (root, profile, rows, out=None, created_utc=None, relocatable=false))]
fn manifest_from_pairs<'py>(
    py: Python<'py>,
    root: &str,
    profile: &str,
    rows: &Bound<'py, PyAny>,
    out: Option<&str>,
    created_utc: Option<&str>,
    relocatable: bool,
) -> PyResult<Bound<'py, PyDict>> {
    run(
        py,
        from_pairs,
        (root, profile, rows),
        (out, created_utc, relocatable),
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(manifest_from_files, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_from_pairs, m)?)?;
    Ok(())
}
