//! Python shims of the split guard: the identity, key and digest of records, `require_file_ids`
//! and the one-call guard. Host-side string logic, so there is no device variant.

use super::super::splits::casefold::key as normalise;
use super::super::splits::digest::{records_digest as digest, written_key};
use super::super::splits::file_id::file_ids;
use super::super::splits::guard::{GuardError, SOURCE_RANK, guard};
use super::super::splits::identity::resolve;
use super::super::splits::naming::Naming;
use super::plane::err;
use super::split_rec::{rec_of, recs_of};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping};

pyo3::create_exception!(
    spectramr_io,
    SplitLeakError,
    PyValueError,
    "One subject (or file) sits in two splits."
);
pyo3::create_exception!(
    spectramr_io,
    SplitIdentityError,
    PyValueError,
    "A record carries no subject, file or synthetic seed, so no split can be checked for it."
);
pyo3::create_exception!(
    spectramr_io,
    MissingFileIdError,
    PyValueError,
    "A volume reached a per-volume consumer without a `file_id`."
);

/// `str(value).strip().casefold()`, the form every identity key is compared in.
#[pyfunction]
#[pyo3(name = "normalise_identity")]
fn normalise_one(value: &str) -> String {
    normalise(value).into_owned()
}

/// `normalise_identity` of each value, in one call.
#[pyfunction]
fn normalise_identities(py: Python<'_>, values: Vec<String>) -> Vec<String> {
    py.detach(|| values.iter().map(|v| normalise(v).into_owned()).collect())
}

/// `split_utils.record_split_key`: the subject as written, else the file, of a path, mapping or
/// object; `ValueError` for a record with neither (Python keys it by its address).
#[pyfunction]
fn record_split_key(record: &Bound<'_, PyAny>) -> PyResult<String> {
    let rec = rec_of(record)?;
    written_key(&rec).map(str::to_owned).map_err(err)
}

/// `(normalised identity, source)` of a record, or `None` when it carries no subject and no file.
/// The identity is `identity::resolve`'s (the M4Raw rung included, so a subject field that
/// contradicts a release-form name raises `ValueError`), under `naming` (`None` or `"release"`, or
/// `"m4raw"` for an M4Raw dataset, which refuses a name that is no patient's).
#[pyfunction]
#[pyo3(signature = (record, naming=None))]
fn record_split_identity(
    record: &Bound<'_, PyAny>,
    naming: Option<&str>,
) -> PyResult<Option<(String, &'static str)>> {
    let naming = Naming::parse_opt(naming).map_err(err)?;
    let rec = rec_of(record)?;
    let f = rec.fields();
    if f.subject().is_none() && f.file().is_none() && rec.bare.as_deref() != Some("") {
        return Ok(None);
    }
    if rec.bare.as_deref() == Some("") {
        return Ok(Some((String::new(), "file")));
    }
    let (key, source) = resolve(&f, naming).map_err(err)?;
    Ok(Some((key.into_owned(), source.as_str())))
}

/// `split_guard.records_digest`: SHA-256 hex of the sorted `[key, file name]` rows of `records`.
#[pyfunction]
fn records_digest(py: Python<'_>, records: &Bound<'_, PyAny>) -> PyResult<String> {
    let recs = recs_of(records)?;
    py.detach(|| digest(&recs)).map_err(err)
}

/// `file_identity.require_file_ids`: each record's `file_id` as text; `MissingFileIdError` names
/// `dataset`, `where` and the first record without one.
#[pyfunction]
#[pyo3(signature = (records, *, dataset, r#where))]
fn require_file_ids(
    records: &Bound<'_, PyAny>,
    dataset: &str,
    r#where: &str,
) -> PyResult<Vec<String>> {
    file_ids(&recs_of(records)?, dataset, r#where).map_err(MissingFileIdError::new_err)
}

/// `split_guard.assert_disjoint_subjects` in one call: `{split name: {records_sha256, n_records,
/// n_identities, identity_source}}` for `splits` (a mapping of name to records), or the refusal:
/// `SplitIdentityError`, `MissingFileIdError` or `SplitLeakError`, all `ValueError`s, with the
/// owner's messages. `naming` is the dataset type's rule: `"m4raw"` for `dataset_type: m4raw`,
/// else `None` (release).
#[pyfunction]
#[pyo3(signature = (splits, dataset, naming=None))]
fn guard_splits<'py>(
    py: Python<'py>,
    splits: &Bound<'py, PyMapping>,
    dataset: &str,
    naming: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let naming = Naming::parse_opt(naming).map_err(err)?;
    let mut named = Vec::new();
    for item in splits.items()?.try_iter()? {
        let (name, records) = item?.extract::<(String, Bound<'py, PyAny>)>()?;
        named.push((name, recs_of(&records)?));
    }
    let stamps = py
        .detach(|| guard(&named, dataset, naming))
        .map_err(|e| match e {
            GuardError::Leak(m) => SplitLeakError::new_err(m),
            GuardError::Identity(m) => SplitIdentityError::new_err(m),
            GuardError::MissingFileId(m) => MissingFileIdError::new_err(m),
            GuardError::Other(e) => err(e),
        })?;
    let out = PyDict::new(py);
    for (name, s) in stamps {
        let d = PyDict::new(py);
        d.set_item("records_sha256", s.records_sha256)?;
        d.set_item("n_records", s.n_records)?;
        d.set_item("n_identities", s.n_identities)?;
        d.set_item("identity_source", s.identity_source)?;
        out.set_item(name, d)?;
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    m.add_function(wrap_pyfunction!(normalise_one, m)?)?;
    m.add_function(wrap_pyfunction!(normalise_identities, m)?)?;
    m.add_function(wrap_pyfunction!(record_split_key, m)?)?;
    m.add_function(wrap_pyfunction!(record_split_identity, m)?)?;
    m.add_function(wrap_pyfunction!(records_digest, m)?)?;
    m.add_function(wrap_pyfunction!(require_file_ids, m)?)?;
    m.add_function(wrap_pyfunction!(guard_splits, m)?)?;
    m.add("SplitLeakError", py.get_type::<SplitLeakError>())?;
    m.add("SplitIdentityError", py.get_type::<SplitIdentityError>())?;
    m.add("MissingFileIdError", py.get_type::<MissingFileIdError>())?;
    let rank = PyDict::new(py);
    for (name, r) in SOURCE_RANK {
        rank.set_item(name, r)?;
    }
    m.add("SPLIT_SOURCE_RANK", rank)?;
    Ok(())
}
