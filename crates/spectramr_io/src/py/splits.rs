//! Python shims of `splits/` and of torch's seeded `randperm`. Host-only: index and string
//! logic with no tensors, so there is no device variant.

use super::super::core::error::Error;
#[cfg(feature = "parity")]
use super::super::rng::pyrandom::shuffled_range;
use super::super::rng::torch_perm::torch_randperm as perm;
#[cfg(feature = "parity")]
use super::super::splits::few_shot::few_shot_subjects as draw;
#[cfg(feature = "parity")]
use super::super::splits::identity::intern;
use super::super::splits::identity::{Columns, KEY_NAMES, Source, resolve_all};
use super::super::splits::naming::Naming;
#[cfg(feature = "parity")]
use super::super::splits::partition::partition;
use super::super::splits::strategy::split as run;
use super::plane::err;
use super::split_args::{parse, select as parse_select};
use super::split_echo::echo;
use numpy::PyArray1;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::{PyDict, PyList, PyString};

type Idx<'py> = Bound<'py, PyArray1<i64>>;
/// `(train, val, test, few_shot_subjects, provenance)`.
type Split<'py> = (
    Idx<'py>,
    Idx<'py>,
    Idx<'py>,
    Vec<String>,
    Bound<'py, PyDict>,
);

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

type Owned = Vec<(String, Vec<Option<PyBackedStr>>)>;

fn extract(columns: &Bound<'_, PyDict>) -> PyResult<Owned> {
    columns
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v.extract()?)))
        .collect()
}

/// Unlike `Columns::from_source`, an unknown key raises and no column leaves the count unknown.
fn table_of_given_keys(owned: &Owned) -> PyResult<Columns<'_>> {
    let mut cols = Columns::default();
    for (key, col) in owned {
        cols.set(key, col.iter().map(|s| s.as_deref()).collect())
            .map_err(err)?;
    }
    Ok(cols)
}

#[cfg(feature = "parity")]
fn indices(py: Python<'_>, v: Vec<usize>) -> Idx<'_> {
    PyArray1::from_vec(py, v.into_iter().map(|i| i as i64).collect())
}

/// The sorted subjects of a few-shot draw: the first `n` of `random.Random(seed).shuffle` over the
/// sorted unique `ids`; `seed` in `[0, 2**64)`. `ValueError` when `n` is outside `[1, unique ids]`.
#[cfg(feature = "parity")]
#[pyfunction]
fn few_shot_subjects(
    py: Python<'_>,
    ids: Vec<PyBackedStr>,
    n: i64,
    seed: u64,
) -> PyResult<Vec<String>> {
    let ids: Vec<&str> = ids.iter().map(|s| &**s).collect();
    let chosen = py.detach(|| draw(&ids, n, seed)).map_err(err)?;
    Ok(chosen.into_iter().map(String::from).collect())
}

/// `split_utils.record_split_identity` over columns of `{key: [str | None, ...]}` (identity keys
/// only, equal lengths): `(identity, source)` per record, source one of `splits::identity::Source`,
/// the identity stripped and casefolded. See `splits/identity.rs` for the precedence and
/// `splits/naming.rs` for `naming` (`None` or `"release"`, or `"m4raw"`); `ValueError` on an
/// unknown key or naming rule, ragged columns, a record with no identity, a subject field that
/// disagrees with the patient its name names, or (`m4raw`) a name that is no patient's.
#[pyfunction]
#[pyo3(signature = (columns, naming=None))]
fn record_identities<'py>(
    py: Python<'py>,
    columns: &Bound<'py, PyDict>,
    naming: Option<&str>,
) -> PyResult<Bound<'py, PyList>> {
    let naming = Naming::parse_opt(naming).map_err(err)?;
    let owned = extract(columns)?;
    let cols = table_of_given_keys(&owned)?;
    let who = py.detach(|| resolve_all(&cols, naming)).map_err(err)?;
    let sources = Source::NAMES.map(|s| PyString::new(py, s));
    PyList::new(
        py,
        who.into_iter()
            .map(|(id, s)| (PyString::new(py, &id), sources[s as usize].clone())),
    )
}

/// `(train_idx, val_idx, test_idx)` of `n` records, ascending; see `splits/partition.rs`.
/// `groups` (a label per record, or None) makes the labels the shuffled units; `seed` is
/// required, in `[0, 2**64)`.
#[cfg(feature = "parity")]
#[pyfunction]
#[pyo3(signature = (n, groups, val_fraction, test_fraction, seed))]
fn partition_records<'py>(
    py: Python<'py>,
    n: usize,
    groups: Option<Vec<PyBackedStr>>,
    val_fraction: f64,
    test_fraction: f64,
    seed: u64,
) -> PyResult<(Idx<'py>, Idx<'py>, Idx<'py>)> {
    let labels: Option<Vec<&str>> = groups.as_ref().map(|g| g.iter().map(|s| &**s).collect());
    let codes = labels
        .map(|l| intern(l.into_iter()).map(|i| i.codes))
        .transpose()
        .map_err(err)?;
    let widen = |v: Vec<usize>| v.into_iter().map(|i| i as i64).collect::<Vec<_>>();
    let p = py
        .detach(|| {
            let p = partition(n, codes.as_deref(), val_fraction, test_fraction, seed)?;
            Ok::<_, Error>((widen(p.train), widen(p.val), widen(p.test)))
        })
        .map_err(err)?;
    Ok((
        PyArray1::from_vec(py, p.0),
        PyArray1::from_vec(py, p.1),
        PyArray1::from_vec(py, p.2),
    ))
}

/// The one split entry point: `(train, val, test, few_shot_subjects, provenance)` over record `columns`
/// (`{column: [str | None, ...]}`; the column names are `splits/identity.rs::KEY_NAMES`).
///
/// `strategy` is a dict whose `kind` is `random`, `pre_split` or `leave_one_out`; the legal keys
/// of each are in `py/split_args.rs::LEGAL` and an unlisted key raises with that table. `seed`
/// is required, in `[0, 2**64)`. `select` is `None` or `{few_shot: (num_subjects, seed), caps:
/// {train, val, test}}`. `naming` is the rule that reads a patient off a file name (see
/// `record_identities`) and is echoed in the provenance. Only the columns the strategy and
/// `select` read are copied out of Python; the others are measured for length.
#[pyfunction]
#[pyo3(name = "split_records", signature = (columns, strategy, seed, select=None, naming=None))]
fn split_records<'py>(
    py: Python<'py>,
    columns: &Bound<'py, PyDict>,
    strategy: &Bound<'py, PyDict>,
    seed: u64,
    select: Option<&Bound<'py, PyDict>>,
    naming: Option<&str>,
) -> PyResult<Split<'py>> {
    let naming = Naming::parse_opt(naming).map_err(err)?;
    let parsed = parse(strategy)?;
    let post = parse_select(select)?;
    let wanted = parsed.with(|st| st.reads(post.needs_identity()));
    let mut owned: Owned = Vec::new();
    let mut lengths: Vec<(String, usize)> = Vec::new();
    for (k, v) in columns.iter() {
        let key = k.extract::<String>()?;
        let slot = KEY_NAMES.iter().position(|n| *n == key);
        if slot.is_some_and(|s| wanted[s]) {
            owned.push((key, v.extract()?));
        } else {
            lengths.push((key, v.len()?));
        }
    }
    let mut cols = table_of_given_keys(&owned)?;
    for (key, n) in &lengths {
        cols.set_len(key, *n).map_err(err)?;
    }
    let out = py
        .detach(|| {
            let out = parsed.with(|st| run(&cols, st, seed, &post, naming))?;
            let widen = |v: Vec<usize>| v.into_iter().map(|i| i as i64).collect::<Vec<_>>();
            let p = out.part;
            let few = out.few_shot;
            Ok::<_, Error>((
                widen(p.train),
                widen(p.val),
                widen(p.test),
                few,
                out.overlap,
            ))
        })
        .map_err(err)?;
    Ok((
        PyArray1::from_vec(py, out.0),
        PyArray1::from_vec(py, out.1),
        PyArray1::from_vec(py, out.2),
        out.3,
        echo(py, &parsed, out.4, naming)?,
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
    m.add_function(wrap_pyfunction!(split_records, m)?)?;
    m.add_function(wrap_pyfunction!(record_identities, m)?)?;
    #[cfg(feature = "parity")]
    {
        m.add_function(wrap_pyfunction!(few_shot_subjects, m)?)?;
        m.add_function(wrap_pyfunction!(partition_records, m)?)?;
        m.add_function(wrap_pyfunction!(pyrandom_permutation, m)?)?;
    }
    Ok(())
}
