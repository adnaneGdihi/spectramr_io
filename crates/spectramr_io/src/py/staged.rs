//! Node-local copies from Python (`core::staged`): register a finished copy, read the counters, and
//! list the files a pass opens in the order it opens them.

use super::super::datasets::specs_files::DICOM_SERIES;
use super::core::dicom_series;
use super::core::error::Error;
use super::core::read_cache::FileId;
use super::core::staged;
use super::datasets::DatasetIndex;
use super::plane::err;
use super::read::to_py;
use pyo3::prelude::*;
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// The identity of the file at `path`, taken before it is copied and given to `staged_register`.
/// Raises `ValueError` for a file changed in the last 2 s: a later change could go unseen.
#[pyfunction]
fn staged_identity(py: Python<'_>, path: PathBuf) -> PyResult<String> {
    py.detach(|| staged::identity(&path))
        .map(|id| id.token())
        .map_err(|e| to_py(&path.display().to_string(), e))
}

/// Read `source` from the finished copy `at` from now on, in every reader of this process.
/// `identity` is `staged_identity(source)` from before the copy: a source that changed since raises
/// `ValueError`, as does a copy of another size.
#[pyfunction]
fn staged_register(py: Python<'_>, source: PathBuf, at: PathBuf, identity: &str) -> PyResult<()> {
    let taken = FileId::from_token(identity).ok_or_else(|| {
        to_py(
            "staged_register",
            Error::Value(format!("identity {identity:?}")),
        )
    })?;
    py.detach(|| staged::register(&source, &at, taken))
        .map_err(|e| to_py(&source.display().to_string(), e))
}

/// Read every file from its own path again; the counters stay.
#[pyfunction]
fn staged_clear(py: Python<'_>) {
    py.detach(staged::clear);
}

/// Since the process started: `entries` registered now; opens `served` from a copy, and opens of the
/// `source` itself (a cached HDF5 handle opens nothing); entries dropped because the copy had
/// `vanished` or was replaced, or because the source had changed (`stale`).
#[pyfunction]
fn staged_stats() -> Vec<(&'static str, u64)> {
    let s = staged::stats();
    vec![
        ("entries", s.entries as u64),
        ("served", s.served),
        ("source", s.source),
        ("vanished", s.vanished),
        ("stale", s.stale),
    ]
}

/// `paths` with every folder replaced by its files.
fn in_folders(paths: Vec<String>) -> Result<Vec<String>, Error> {
    let mut out = Vec::with_capacity(paths.len());
    for p in paths {
        if !Path::new(&p).is_dir() {
            out.push(p);
            continue;
        }
        for f in dicom_series::files(Path::new(&p))? {
            let name = f.into_os_string().into_string();
            out.push(name.map_err(|f| Error::Value(format!("{f:?} is not UTF-8")))?);
        }
    }
    Ok(out)
}

/// The files the items `order` of `index` read, each once, by first use; a DICOM folder gives the
/// files a read of it opens.
#[pyfunction]
fn staged_first_use(
    py: Python<'_>,
    index: &DatasetIndex,
    order: Vec<usize>,
) -> PyResult<Vec<String>> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for i in order {
        let e = index.index().entry(i).map_err(err)?;
        // The links are what an item of a group reads; the entry's own path is one of them.
        for p in e.links.iter().map(|(_, p)| p).chain([&e.path]) {
            if seen.insert(p.as_str()) {
                out.push(p.clone());
            }
        }
    }
    if index.index().family == DICOM_SERIES.name {
        return py.detach(|| in_folders(out)).map_err(err);
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(staged_identity, m)?)?;
    m.add_function(wrap_pyfunction!(staged_register, m)?)?;
    m.add_function(wrap_pyfunction!(staged_clear, m)?)?;
    m.add_function(wrap_pyfunction!(staged_stats, m)?)?;
    m.add_function(wrap_pyfunction!(staged_first_use, m)?)?;
    Ok(())
}
