//! Python shims of `manifest/`: build, read, build-all and `load_index`. Host-only (JSON, file
//! metadata and index arithmetic), so there is no device variant. Every refusal is the crate's
//! `ValueError`. Records cross as columns (one list per record column), not one dict per row.

use super::super::core::error::Error;
use super::super::core::py_json::Value;
use super::super::manifest::build_all::build_all;
use super::super::manifest::clock::now_utc;
use super::super::manifest::load::{Indexed, load_index as run};
use super::super::manifest::model::Manifest;
use super::super::manifest::profile::{keys, profile_for};
use super::super::manifest::record::{Cellref, FIELDS, Record};
use super::super::manifest::scan::build_without;
use super::super::manifest::source;
use super::super::splits::naming::Naming;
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

/// `{column: [value | None, ...]}` over `FIELDS`: the record table by column.
fn columns<'py>(py: Python<'py>, records: &[Record]) -> PyResult<Bound<'py, PyDict>> {
    let mut cols: Vec<Vec<Bound<'py, PyAny>>> = FIELDS
        .iter()
        .map(|_| Vec::with_capacity(records.len()))
        .collect();
    for r in records {
        for (col, cell) in cols.iter_mut().zip(r.cells()) {
            col.push(match cell {
                Cellref::Str(s) => s.into_pyobject(py)?.into_any(),
                Cellref::UInt(n) => n.into_pyobject(py)?.into_any(),
                Cellref::Num(x) => x.into_pyobject(py)?.into_any(),
                Cellref::Absent => py.None().into_bound(py),
            });
        }
    }
    let d = PyDict::new(py);
    for (name, col) in FIELDS.iter().zip(cols) {
        d.set_item(name, PyList::new(py, col)?)?;
    }
    Ok(d)
}

pub(super) fn describe<'py>(
    py: Python<'py>,
    m: &Manifest,
    with_records: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("dataset", to_py(py, &m.dataset)?)?;
    d.set_item("layout", to_py(py, &m.layout)?)?;
    d.set_item("data_root", &m.data_root)?;
    d.set_item("generated", to_py(py, &m.generated)?)?;
    d.set_item("n_records", m.records.len())?;
    if with_records {
        d.set_item("records", columns(py, &m.records)?)?;
    }
    Ok(d)
}

/// The profile keys `manifest_build` accepts.
#[pyfunction]
fn manifest_profiles() -> Vec<&'static str> {
    keys()
}

/// Scans `root` as dataset profile `profile` and returns the manifest as a dict (`records` as
/// columns); with `out`, writes it there and adds `manifest_digest` and `path`. `relocatable`
/// writes `data_root: ""`. `created_utc` defaults to the clock. `exclude_dirs` names directories
/// under `root` to leave out besides the profile's; each must exist, and all are stamped.
#[pyfunction]
#[pyo3(signature = (root, profile, out=None, created_utc=None, relocatable=false, exclude_dirs=vec![]))]
fn manifest_build<'py>(
    py: Python<'py>,
    root: &str,
    profile: &str,
    out: Option<&str>,
    created_utc: Option<&str>,
    relocatable: bool,
    exclude_dirs: Vec<String>,
) -> PyResult<Bound<'py, PyDict>> {
    let (m, digest) = py
        .detach(|| {
            let when = created_utc.map_or_else(now_utc, str::to_owned);
            let m = build_without(
                Path::new(root),
                profile_for(profile)?,
                &exclude_dirs,
                (&when, relocatable),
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

/// The manifest at `path`, read strictly; `manifest_digest` is the digest of its bytes and
/// `root` the directory its record paths start from. `with_records=False` leaves the table out.
#[pyfunction]
#[pyo3(signature = (path, with_records=true))]
fn manifest_read<'py>(
    py: Python<'py>,
    path: &str,
    with_records: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let r = py.detach(|| source::read(Path::new(path))).map_err(err)?;
    let d = describe(py, &r.manifest, with_records)?;
    d.set_item("manifest_digest", r.digest)?;
    d.set_item("root", r.root.to_string_lossy().as_ref())?;
    Ok(d)
}

/// One manifest per dataset profile under `databases`, written to `out` as `<profile>.json`.
/// Returns one dict per dataset: `key`, `status` (`written`, `refused`, `skipped`, `error`),
/// `reason`, `records`, `seconds`, `out`, `manifest_digest`. A dataset with no manifest is
/// reported with its reason; nothing is skipped silently.
#[pyfunction]
#[pyo3(signature = (databases, out, created_utc=None, relocatable=false))]
fn manifest_build_all<'py>(
    py: Python<'py>,
    databases: &str,
    out: &str,
    created_utc: Option<&str>,
    relocatable: bool,
) -> PyResult<Bound<'py, PyList>> {
    let done = py
        .detach(|| {
            let when = created_utc.map_or_else(now_utc, str::to_owned);
            build_all(Path::new(databases), Path::new(out), &when, relocatable)
        })
        .map_err(err)?;
    let rows = done
        .iter()
        .map(|o| {
            let d = PyDict::new(py);
            d.set_item("key", &o.key)?;
            d.set_item("status", o.status)?;
            d.set_item("reason", &o.reason)?;
            d.set_item("records", o.records)?;
            d.set_item("seconds", o.seconds)?;
            d.set_item("out", &o.out)?;
            d.set_item("manifest_digest", &o.manifest_digest)?;
            Ok(d)
        })
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, rows)
}

fn indices<'py>(py: Python<'py>, v: &[usize]) -> Bound<'py, PyArray1<i64>> {
    PyArray1::from_vec(py, v.iter().map(|&i| i as i64).collect())
}

fn provenance<'py>(py: Python<'py>, x: &Indexed) -> PyResult<Bound<'py, PyDict>> {
    let (p, m) = (&x.provenance, &x.manifest);
    let d = PyDict::new(py);
    d.set_item(
        "source",
        if p.manifest_digest.is_some() {
            "manifest"
        } else {
            "directory"
        },
    )?;
    d.set_item("source_path", &p.source_path)?;
    d.set_item("manifest_digest", &p.manifest_digest)?;
    d.set_item("tree_digest", m.tree_digest())?;
    d.set_item("records_digest", m.records_digest())?;
    d.set_item("digest_algorithm", m.generated.str_at("digest_algorithm"))?;
    d.set_item("n_records", m.records.len())?;
    d.set_item("manifest_version", super::super::manifest::model::VERSION)?;
    d.set_item("crate_version", env!("CARGO_PKG_VERSION"))?;
    d.set_item("dataset_kind", m.kind())?;
    d.set_item("builder", m.generated.str_at("builder"))?;
    d.set_item(
        "exclude_dirs",
        m.generated
            .get("exclude_dirs")
            .map(|v| to_py(py, v))
            .transpose()?,
    )?;
    d.set_item("seed", p.seed)?;
    d.set_item("naming", p.naming.as_str())?;
    d.set_item("strategy", to_py(py, &p.strategy)?)?;
    d.set_item("select", to_py(py, &p.select)?)?;
    Ok(d)
}

/// Splits the records of `source` (a manifest file, or a directory with `profile=`) and returns
/// a dict: `train`, `val`, `test` (int64 indices into the records), `few_shot_subjects`,
/// `records` (columns, unless `with_records=False`), `dataset`, `layout`, `root` and
/// `provenance`. `strategy`, `seed`, `select` and `naming` are `split_records`'; the provenance digests
/// the record table before the split and echoes the resolved strategy.
#[pyfunction]
#[pyo3(signature = (source, strategy, seed, select=None, profile=None, with_records=true, naming=None))]
#[allow(clippy::too_many_arguments)]
fn load_index<'py>(
    py: Python<'py>,
    source: &str,
    strategy: &Bound<'py, PyDict>,
    seed: u64,
    select: Option<&Bound<'py, PyDict>>,
    profile: Option<&str>,
    with_records: bool,
    naming: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let naming = Naming::parse_opt(naming).map_err(err)?;
    let parsed = parse(strategy)?;
    let post = parse_select(select)?;
    let x = py
        .detach(|| parsed.with(|st| run(Path::new(source), profile, st, seed, &post, naming)))
        .map_err(err)?;
    let d = describe(py, &x.manifest, with_records)?;
    d.set_item("train", indices(py, &x.train))?;
    d.set_item("val", indices(py, &x.val))?;
    d.set_item("test", indices(py, &x.test))?;
    d.set_item("few_shot_subjects", &x.few_shot)?;
    d.set_item("root", x.root.to_string_lossy().as_ref())?;
    d.set_item("provenance", provenance(py, &x)?)?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(manifest_profiles, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_build, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_read, m)?)?;
    m.add_function(wrap_pyfunction!(manifest_build_all, m)?)?;
    m.add_function(wrap_pyfunction!(load_index, m)?)?;
    Ok(())
}
