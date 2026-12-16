//! Python shims of `splits/` and of torch's seeded `randperm`. Host-only: index and string
//! logic with no tensors, so there is no device variant.

#[cfg(feature = "parity")]
use super::super::rng::pyrandom::shuffled_range;
use super::super::rng::torch_perm::torch_randperm as perm;
use super::super::splits::few_shot::few_shot_subjects as draw;
use super::super::splits::identity::{FILE_KEYS, Record, SUBJECT_KEYS, resolve_all};
use super::super::splits::partition::{Spec, partition};
use super::super::splits::site::{Require, split_by_site as split};
use super::plane::err;
use numpy::PyArray1;
use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use std::collections::HashMap;

type Idx<'py> = Bound<'py, PyArray1<i64>>;

/// The low 32 bits torch's CPU generator keeps of `manual_seed(seed)`; torch refuses a seed
/// outside `[-2**63, 2**64)`, so this does too.
fn torch_seed(seed: i128) -> PyResult<u32> {
    if !(-(1i128 << 63)..(1i128 << 64)).contains(&seed) {
        return Err(PyOverflowError::new_err(format!(
            "seed {seed} is outside torch's manual_seed range [-2**63, 2**64)"
        )));
    }
    Ok(seed as u64 as u32)
}

/// `torch.randperm(n, generator=torch.Generator().manual_seed(seed))` as int64, bitwise.
/// Serves `n < 2**32 // 20` (torch's 32-bit path) and raises `ValueError` beyond it.
#[pyfunction]
fn torch_randperm(py: Python<'_>, n: usize, seed: i128) -> PyResult<Idx<'_>> {
    let seed = torch_seed(seed)?;
    let v = py.detach(|| perm(seed, n)).map_err(err)?;
    Ok(PyArray1::from_vec(py, v))
}

fn indices(py: Python<'_>, v: Vec<usize>) -> Idx<'_> {
    PyArray1::from_vec(py, v.into_iter().map(|i| i as i64).collect())
}

/// `(train_idx, val_idx, test_idx)` into `sites`: `partition_by_site`, `validate_test_sites`'s
/// site checks and `drop_test_sites`, in that order. `sites` and the three lists are resolved
/// strings (stripped, `str.casefold`ed), as `record_site` and `normalise_sites` give them; an
/// unfolded string raises `ValueError`. `test_idx` is train's dropped records, then val's.
/// The `dataset_type` and paired-route checks of `validate_test_sites` stay config glue.
#[pyfunction]
#[pyo3(signature = (sites, holdout_site=None, train_sites=None, test_sites=None,
                    require_holdout_match=true, require_train_sites_match=true))]
fn split_by_site<'py>(
    py: Python<'py>,
    sites: Vec<String>,
    holdout_site: Option<Vec<String>>,
    train_sites: Option<Vec<String>>,
    test_sites: Option<Vec<String>>,
    require_holdout_match: bool,
    require_train_sites_match: bool,
) -> PyResult<(Idx<'py>, Idx<'py>, Idx<'py>)> {
    let require = Require {
        holdout_match: require_holdout_match,
        train_sites_match: require_train_sites_match,
    };
    let (h, t, x) = (
        holdout_site.unwrap_or_default(),
        train_sites.unwrap_or_default(),
        test_sites.unwrap_or_default(),
    );
    let r = py
        .detach(|| split(&sites, &h, &t, &x, require))
        .map_err(err)?;
    Ok((
        indices(py, r.train),
        indices(py, r.val),
        indices(py, r.test),
    ))
}

/// The sorted subjects `select_few_shot` keeps from `ids` (identities, duplicates allowed):
/// `torch.randperm(len(unique_sorted_ids), generator=Generator().manual_seed(seed))[:n]`.
/// `ValueError` when `n` is outside `[1, number of unique ids]`.
#[pyfunction]
fn few_shot_subjects(
    py: Python<'_>,
    ids: Vec<String>,
    n: i64,
    seed: i128,
) -> PyResult<Vec<String>> {
    let seed = torch_seed(seed)?;
    py.detach(|| draw(&ids, n, seed)).map_err(err)
}

type Table = Vec<HashMap<String, Option<String>>>;

/// The identity fields of each record dict; a key outside `SUBJECT_KEYS` and `FILE_KEYS`
/// raises, so a misspelt field cannot silently fall through to the file.
fn records(table: Table) -> PyResult<Vec<Record>> {
    let slot = |k: &str| {
        let hit = |keys: &[&str]| keys.iter().position(|x| *x == k);
        (hit(&SUBJECT_KEYS), hit(&FILE_KEYS))
    };
    table
        .into_iter()
        .map(|row| {
            let mut r = Record::default();
            for (k, v) in row {
                match slot(&k) {
                    (Some(i), _) => r.subjects[i] = v,
                    (_, Some(i)) => r.files[i] = v,
                    _ => {
                        return Err(PyValueError::new_err(format!(
                            "record key {k:?} is not an identity field; expected one of {:?} \
                             or {:?}",
                            SUBJECT_KEYS, FILE_KEYS
                        )));
                    }
                }
            }
            Ok(r)
        })
        .collect()
}

/// `(identity, source)` per record: `record_split_identity`'s precedence (subject field, BIDS
/// `sub-` label, file) with the M4Raw release name between label and file; `source` is one of
/// `subject_field`, `subject_label`, `m4raw_name`, `file`. Each record is a dict of the keys
/// `subject_id`, `patient_id`, `subject`, `relative_path`, `primary_path`, `file_id`, `path`,
/// `file`, `input` (str or None). `ValueError` for a record with none of them, a key outside
/// them, or a subject field that disagrees with a release-form file name.
#[pyfunction]
fn record_identities(py: Python<'_>, table: Table) -> PyResult<Vec<(String, &'static str)>> {
    let recs = records(table)?;
    let out = py.detach(|| resolve_all(&recs)).map_err(err)?;
    Ok(out.into_iter().map(|(i, s)| (i, s.as_str())).collect())
}

/// `(train_idx, val_idx, test_idx, identity_sources)` of an unsplit record table: shuffle the
/// indices with `random.Random(seed).shuffle`, group by identity in first-seen order when
/// `group_by_identity`, carve test from the tail then val from the remainder
/// (`split_index_three_way_grouped`), and return each side ascending in record order.
/// `identity_sources` is per record when grouped, else empty. `seed` is required, in
/// `[0, 2**64)`; `OverflowError` outside it. `ValueError` for the refusals of the Python owner
/// and for a non-finite fraction.
#[pyfunction]
fn partition_records<'py>(
    py: Python<'py>,
    table: Table,
    val_fraction: f64,
    test_fraction: f64,
    group_by_identity: bool,
    seed: u64,
) -> PyResult<(Idx<'py>, Idx<'py>, Idx<'py>, Vec<&'static str>)> {
    let recs = records(table)?;
    let spec = Spec {
        val_fraction,
        test_fraction,
        group_by_identity,
        seed,
    };
    let p = py.detach(|| partition(&recs, &spec)).map_err(err)?;
    let sources = p.identity_sources.iter().map(|s| s.as_str()).collect();
    Ok((
        indices(py, p.train),
        indices(py, p.val),
        indices(py, p.test),
        sources,
    ))
}

/// `list(range(n))` after `random.Random(seed).shuffle`, as int64, bitwise.
#[cfg(feature = "parity")]
#[pyfunction]
fn pyrandom_permutation(py: Python<'_>, n: usize, seed: u64) -> Idx<'_> {
    indices(py, py.detach(|| shuffled_range(n, seed)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(torch_randperm, m)?)?;
    m.add_function(wrap_pyfunction!(split_by_site, m)?)?;
    m.add_function(wrap_pyfunction!(few_shot_subjects, m)?)?;
    m.add_function(wrap_pyfunction!(record_identities, m)?)?;
    m.add_function(wrap_pyfunction!(partition_records, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(pyrandom_permutation, m)?)?;
    Ok(())
}
