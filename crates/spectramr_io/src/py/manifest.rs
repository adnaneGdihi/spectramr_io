//! Python shims of `manifest/`: build, read and `load_index`. Host-only (JSON, file metadata and
//! index arithmetic), so there is no device variant. Every refusal is the crate's `ValueError`.

use super::super::core::py_json::Value;
use super::super::manifest::clock::now_utc;
use super::super::manifest::load::{Indexed, load_index as run};
use super::super::manifest::model::Manifest;
use super::super::manifest::profile::{keys, profile};
use super::super::manifest::record::Record;
use super::super::manifest::scan::build;
use super::super::manifest::source;
use super::plane::err;
use super::split_args::{parse, select as parse_select};
use numpy::PyArray1;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use std::path::Path;

fn to_py<'py>(py: Python<'py>, v: &Value) -> PyResult<Bound<'py, PyAny>> {
    Ok(match v {
        Value::Null => py.None().into_bound(py),
        Value::Bool(b) => b.into_pyobject(py)?.to_owned().into_any(),
        Value::Num(x, t) => match t.parse::<u64>() {
            Ok(n) => n.into_pyobject(py)?.into_any(),
            Err(_) => x.into_pyobject(py)?.into_any(),
        },
        Value::Str(s) => s.into_pyobject(py)?.into_any(),
        Value::Arr(a) => PyList::new(
            py,
            a.iter()
                .map(|x| to_py(py, x))
                .collect::<PyResult<Vec<_>>>()?,
        )?
        .into_any(),
        Value::Obj(o) => {
            let d = PyDict::new(py);
            for (k, x) in o {
                d.set_item(k, to_py(py, x)?)?;
            }
            d.into_any()
        }
    })
}

fn record<'py>(py: Python<'py>, r: &Record) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    for (k, v) in [
        ("id", Some(&r.id)),
        ("subject_id", Some(&r.subject_id)),
        ("path", Some(&r.path)),
        ("contrast", Some(&r.contrast)),
        ("session", r.session.as_ref()),
        ("site", r.site.as_ref()),
        ("repetition", r.repetition.as_ref()),
        ("target_path", r.target_path.as_ref()),
        ("target_contrast", r.target_contrast.as_ref()),
        ("pairing_status", r.pairing_status.as_ref()),
        ("split_hint", r.split_hint.as_ref()),
        ("coil_map_path", r.coil_map_path.as_ref()),
        ("qc", r.qc.as_ref()),
    ] {
        d.set_item(k, v)?;
    }
    for (k, v) in [("slice", r.slice), ("n_slices", r.n_slices)] {
        d.set_item(k, v)?;
    }
    d.set_item("field_strength", r.field_strength)?;
    d.set_item("size_bytes", r.size_bytes)?;
    d.set_item("mtime_ns", r.mtime_ns)?;
    Ok(d)
}

fn describe<'py>(py: Python<'py>, m: &Manifest) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dataset", to_py(py, &m.dataset)?)?;
    d.set_item("layout", to_py(py, &m.layout)?)?;
    d.set_item("data_root", &m.data_root)?;
    let records = m
        .records
        .iter()
        .map(|r| record(py, r))
        .collect::<PyResult<Vec<_>>>()?;
    d.set_item("records", PyList::new(py, records)?)?;
    let g = &m.generated;
    for (k, v) in [
        ("crate_version", &g.crate_version),
        ("created_utc", &g.created_utc),
        ("tree_sha256", &g.tree_sha256),
        ("records_sha256", &g.records_sha256),
    ] {
        d.set_item(k, v)?;
    }
    Ok(d)
}

/// The profile keys `manifest_build` accepts.
#[pyfunction]
fn manifest_profiles() -> Vec<&'static str> {
    keys()
}

/// Scans `root` as dataset kind `profile` and returns the manifest as a dict; with `out`, writes
/// it there and adds `manifest_sha256` and `path`. `relocatable` writes `data_root: ""`.
/// `created_utc` defaults to the clock.
#[pyfunction]
#[pyo3(signature = (root, profile, out=None, created_utc=None, relocatable=false))]
fn manifest_build<'py>(
    py: Python<'py>,
    root: &str,
    profile: &str,
    out: Option<&str>,
    created_utc: Option<&str>,
    relocatable: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let built = py
        .detach(|| {
            let when = created_utc.map_or_else(now_utc, str::to_owned);
            let m = build(Path::new(root), self::profile(profile)?, &when, relocatable)?;
            let sha = out.map(|p| source::write(Path::new(p), &m)).transpose()?;
            Ok::<_, super::super::core::error::Error>((m, sha))
        })
        .map_err(err)?;
    let d = describe(py, &built.0)?;
    if let (Some(sha), Some(p)) = (built.1, out) {
        d.set_item("manifest_sha256", sha)?;
        d.set_item("path", p)?;
    }
    Ok(d)
}

/// The manifest at `path`, read strictly; `manifest_sha256` is the hash of its bytes and `root`
/// the directory its record paths start from.
#[pyfunction]
fn manifest_read<'py>(py: Python<'py>, path: &str) -> PyResult<Bound<'py, PyDict>> {
    let r = py.detach(|| source::read(Path::new(path))).map_err(err)?;
    let d = describe(py, &r.manifest)?;
    d.set_item("manifest_sha256", r.sha256)?;
    d.set_item("root", r.root.to_string_lossy().as_ref())?;
    Ok(d)
}

fn indices<'py>(py: Python<'py>, v: &[usize]) -> Bound<'py, PyArray1<i64>> {
    PyArray1::from_vec(py, v.iter().map(|&i| i as i64).collect())
}

fn provenance<'py>(
    py: Python<'py>,
    x: &Indexed,
    strategy: &Bound<'py, PyDict>,
    select: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyDict>> {
    let p = &x.provenance;
    let d = PyDict::new(py);
    d.set_item("source", p.source)?;
    d.set_item("source_path", &p.source_path)?;
    d.set_item("manifest_sha256", &p.manifest_sha256)?;
    d.set_item("tree_sha256", &p.tree_sha256)?;
    d.set_item("records_digest", &p.records_digest)?;
    d.set_item("n_records", p.n_records)?;
    d.set_item("manifest_version", p.manifest_version)?;
    d.set_item("crate_version", p.crate_version)?;
    d.set_item("dataset_kind", &p.dataset_kind)?;
    d.set_item("seed", p.seed)?;
    d.set_item("strategy", strategy.copy()?)?;
    d.set_item("select", select.map(|s| s.copy()).transpose()?)?;
    Ok(d)
}

/// Splits the records of `source` (a manifest file, or a directory with `profile=`) and returns
/// a dict: `train`, `val`, `test` (int64 indices into `records`), `few_shot_subjects`, `records`,
/// `dataset`, `layout`, `root` and `provenance`. `strategy`, `seed` and `select` are
/// `split_records`'; the provenance digests the record table before the split.
#[pyfunction]
#[pyo3(signature = (source, strategy, seed, select=None, profile=None))]
fn load_index<'py>(
    py: Python<'py>,
    source: &str,
    strategy: &Bound<'py, PyDict>,
    seed: u64,
    select: Option<&Bound<'py, PyDict>>,
    profile: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let parsed = parse(strategy)?;
    let post = parse_select(select)?;
    let x = py
        .detach(|| parsed.with(|st| run(Path::new(source), profile, st, seed, &post)))
        .map_err(err)?;
    let d = describe(py, &x.manifest)?;
    d.set_item("train", indices(py, &x.train))?;
    d.set_item("val", indices(py, &x.val))?;
    d.set_item("test", indices(py, &x.test))?;
    d.set_item("few_shot_subjects", &x.few_shot)?;
    d.set_item("root", x.root.to_string_lossy().as_ref())?;
    d.set_item("provenance", provenance(py, &x, strategy, select)?)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(manifest_profiles, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_build, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_read, m)?)?;
    m.add_function(wrap_pyfunction!(load_index, m)?)?;
    Ok(())
}
