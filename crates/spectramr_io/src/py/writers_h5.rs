//! Python surface of the HDF5 writer (`core/hdf5_writer.rs`): h5py's `create_dataset` options
//! the owners pass (`compression="gzip"`, `compression_opts`, `shuffle`, `chunks`), dataset paths
//! with intermediate groups, either byte order, and root attributes of h5py's scalar and array
//! types. Arrays are borrowed, never copied; the GIL is released for the write, which is
//! published through `core/publish.rs`.

use super::core::gzip_writer::MAX_THREADS;
use super::core::hdf5_writer::{self, Attr, Contents, Dataset, Filters, Storage, Text};
use super::core::publish::publish;
use super::core::scoped_par;
use super::plane::err;
use super::writers::{int_arg, threads_arg};
use super::writers_files::borrow;
use super::writers_h5_attrs::{AttrValue, attr_values, string_values};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use std::collections::HashMap;
use std::path::PathBuf;

/// h5py's `DEFAULT_GZIP`.
const DEFAULT_GZIP: i64 = 4;

/// `(compression, compression_opts, shuffle)` as h5py's `fill_dcpl` reads them.
pub(super) fn filters(
    compression: Option<&str>,
    opts: Option<&Bound<'_, PyAny>>,
    shuffle: bool,
) -> PyResult<Option<Filters>> {
    let opts = opts.filter(|o| !o.is_none());
    let deflate = match (compression, opts) {
        (None, None) => None,
        (None, Some(_)) => {
            return Err(PyTypeError::new_err("Compression method must be specified"));
        }
        (Some("gzip"), o) => {
            let level = int_arg("compression_opts", o, DEFAULT_GZIP)?;
            if !(0..=9).contains(&level) {
                return Err(PyValueError::new_err(format!(
                    "GZIP setting must be an integer from 0-9, not {level}"
                )));
            }
            Some(level as u32)
        }
        (Some(other), _) => {
            return Err(PyValueError::new_err(format!(
                "Compression filter \"{other}\" is unavailable natively; only \"gzip\" is written"
            )));
        }
    };
    Ok((shuffle || deflate.is_some()).then_some(Filters { shuffle, deflate }))
}

/// h5py's `chunks` argument, parsed once: absent, `True` (guess every dataset), or shapes by key.
pub(super) enum Chunks {
    Default,
    Guess,
    Given(HashMap<String, Vec<usize>>),
}

pub(super) fn parse_chunks(
    chunks: Option<&Bound<'_, PyAny>>,
    arrays: &Bound<'_, PyDict>,
) -> PyResult<Chunks> {
    let Some(c) = chunks.filter(|c| !c.is_none()) else {
        return Ok(Chunks::Default);
    };
    if c.is_instance_of::<PyBool>() {
        return match c.is_truthy()? {
            true => Ok(Chunks::Guess),
            false => Err(PyValueError::new_err(
                "chunks=False is not an h5py option; pass None",
            )),
        };
    }
    let d = c
        .cast::<PyDict>()
        .map_err(|_| PyTypeError::new_err("chunks must be None, True or a dict of key -> shape"))?;
    let mut given = HashMap::new();
    for (k, shape) in d.iter() {
        if !arrays.contains(&k)? {
            return Err(PyValueError::new_err(format!(
                "chunks names {k}, which is not an array"
            )));
        }
        given.insert(k.extract::<String>()?, shape.extract::<Vec<usize>>()?);
    }
    Ok(Chunks::Given(given))
}

/// The storage of `key`: a given chunk shape, else chunked (guessed) when `chunks=True` or a
/// filter is on, else contiguous.
pub(super) fn storage(key: &str, chunks: &Chunks, f: Option<Filters>) -> Storage {
    let none = Filters {
        shuffle: false,
        deflate: None,
    };
    let given = match chunks {
        Chunks::Given(g) => g.get(key).cloned(),
        _ => None,
    };
    match (given, f) {
        (Some(c), f) => Storage::Chunked {
            chunks: Some(c),
            filters: f.unwrap_or(none),
        },
        (None, Some(f)) => Storage::Chunked {
            chunks: None,
            filters: f,
        },
        (None, None) if matches!(chunks, Chunks::Guess) => Storage::Chunked {
            chunks: None,
            filters: none,
        },
        (None, None) => Storage::Contiguous,
    }
}

/// `h5py.File(path, "w")` with `create_dataset(key, data=a, **options)` per array (dict
/// order) and `f.attrs[k] = v` per `str` attribute, published through a temp sibling.
#[pyfunction]
#[pyo3(signature = (
    path, arrays, *, compression=None, compression_opts=None, shuffle=false, chunks=None,
    attrs=None, threads=None, strings=None, dataset_attrs=None, filtered=None
))]
#[allow(clippy::too_many_arguments)]
fn write_h5(
    py: Python<'_>,
    path: PathBuf,
    arrays: &Bound<'_, PyDict>,
    compression: Option<&str>,
    compression_opts: Option<&Bound<'_, PyAny>>,
    shuffle: bool,
    chunks: Option<&Bound<'_, PyAny>>,
    attrs: Option<&Bound<'_, PyDict>>,
    threads: Option<&Bound<'_, PyAny>>,
    strings: Option<&Bound<'_, PyDict>>,
    dataset_attrs: Option<&Bound<'_, PyDict>>,
    filtered: Option<Vec<String>>,
) -> PyResult<()> {
    let f = filters(compression, compression_opts, shuffle)?;
    let chunks = parse_chunks(chunks, arrays)?;
    // None: the run's thread setting; the bytes do not depend on it (chunks compress alone).
    let threads = match threads {
        None => scoped_par::threads()
            .map_err(|e| err(e.into()))?
            .min(MAX_THREADS),
        t => threads_arg(t)?,
    };
    let items: Vec<(String, Bound<'_, PyAny>)> = arrays
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v)))
        .collect::<PyResult<_>>()?;
    let mut borrowed = Vec::with_capacity(items.len());
    for (k, v) in &items {
        let b = borrow(k, v)?;
        // `filtered` names the keys the compression applies to; the others are stored plain.
        let fk = f.filter(|_| filtered.as_ref().is_none_or(|ks| ks.contains(k)));
        borrowed.push((b, storage(k, &chunks, fk)));
    }
    let datasets: Vec<Dataset> = items
        .iter()
        .zip(&borrowed)
        .map(|((k, _), (b, s))| Dataset {
            name: k,
            view: &b.view,
            dtype: b.dtype,
            big: b.big,
            storage: s.clone(),
        })
        .collect();
    let values = attr_values(py, attrs)?;
    let pairs: Vec<(&str, Attr)> = values.iter().map(AttrValue::attr).collect();
    let owned = string_values(strings)?;
    let texts: Vec<Text> = owned
        .iter()
        .map(|(k, v, utf8)| Text {
            name: k,
            value: v,
            utf8: *utf8,
        })
        .collect();
    let mut per_object = Vec::new();
    for (k, v) in dataset_attrs.into_iter().flat_map(|d| d.iter()) {
        per_object.push((
            k.extract::<String>()?,
            attr_values(py, Some(v.cast::<PyDict>()?))?,
        ));
    }
    let object_attrs: Vec<(&str, Vec<(&str, Attr)>)> = per_object
        .iter()
        .map(|(k, vs)| (k.as_str(), vs.iter().map(AttrValue::attr).collect()))
        .collect();
    let contents = Contents {
        datasets: &datasets,
        strings: &texts,
        attrs: &pairs,
        object_attrs: &object_attrs,
    };
    // Checked before the temp file exists; the write uses what the check decided.
    let plan = hdf5_writer::plan(&contents).map_err(err)?;
    py.detach(|| publish(&path, |out| hdf5_writer::write_plan(out, &plan, threads)))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_h5, m)?)
}
