//! Python surface of the HDF5 copy-through rewrite and append (`core/hdf5_copy.rs`):
//! `rewrite_h5` is h5py's "copy every member into a new file, replacing some and dropping
//! others"; `append_h5` is `h5py.File(path, "a")` adding datasets, string datasets, groups and
//! attributes. The engine is `writers_h5_emit.rs`: both read the source whole, then write one
//! file published through `core/publish.rs`. File I/O is host-only: there is no device path.

use super::core::hdf5_writer_groups::normal;
use super::writers_h5_emit::{Mode, Options, Request, emit};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use std::path::PathBuf;

/// `drop_prefix` or `drop`: one `str` or a sequence of them.
fn prefixes(what: &str, obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let bad = || PyTypeError::new_err(format!("{what} must be a str or a sequence of str"));
    let Some(o) = obj.filter(|o| !o.is_none()) else {
        return Ok(Vec::new());
    };
    if o.is_instance_of::<PyString>() {
        return Ok(vec![o.extract()?]);
    }
    if !(o.is_instance_of::<PyList>() || o.is_instance_of::<PyTuple>()) {
        return Err(bad());
    }
    o.try_iter()?
        .map(|x| x?.extract::<String>().map_err(|_| bad()))
        .collect()
}

/// Copy `src` to `dst` as h5py's `File.copy` of every member would, except: top-level members
/// whose name starts with a `drop_prefix` and the paths in `drop` (a dataset, or a group with
/// all below it, at any depth, as `del f[path]`; a path the file lacks raises `KeyError`) are
/// left out (their names are returned), the datasets named in `replace` (`{path: array}`,
/// written with `compression`/`chunks`/`shuffle`) take their attributes from the original,
/// `attrs` are set on the root over the source's and `dataset_attrs` (`{path: {name: value}}`)
/// on any dataset or group. Groups (empty ones too), their attributes, compound and fixed-string
/// datasets and `maxshape` are carried; a soft, external or aliasing hard link, a user block and
/// a variable-length dataset raise. `src` and `dst` may be the same path.
#[pyfunction]
#[pyo3(signature = (
    src, dst, *, replace=None, drop_prefix=None, attrs=None, compression=None,
    compression_opts=None, shuffle=false, chunks=None, threads=None, drop=None,
    dataset_attrs=None
))]
#[allow(clippy::too_many_arguments)]
fn rewrite_h5(
    py: Python<'_>,
    src: PathBuf,
    dst: PathBuf,
    replace: Option<&Bound<'_, PyDict>>,
    drop_prefix: Option<&Bound<'_, PyAny>>,
    attrs: Option<&Bound<'_, PyDict>>,
    compression: Option<&str>,
    compression_opts: Option<&Bound<'_, PyAny>>,
    shuffle: bool,
    chunks: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    drop: Option<&Bound<'_, PyAny>>,
    dataset_attrs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Vec<String>> {
    let empty = PyDict::new(py);
    let o = Options {
        compression,
        compression_opts,
        shuffle,
        chunks,
        threads,
    };
    let r = Request {
        mode: Mode::Replace,
        drop_prefix: prefixes("drop_prefix", drop_prefix)?,
        drop: prefixes("drop", drop)?.iter().map(|p| normal(p)).collect(),
        arrays: replace.unwrap_or(&empty),
        attrs,
        strings: None,
        dataset_attrs,
        groups: None,
    };
    emit(py, (Some(&src), &dst), &r, &o)
}

/// `h5py.File(path, "a")`: add the datasets in `arrays`, the string datasets in `strings`
/// (`str`, `bytes`, `numpy.bytes_` as `write_h5`), the `groups` (a dict of path -> attributes, or
/// a list of paths) and set `attrs` on the root and `dataset_attrs` (`{path: {name: value}}`) on
/// any dataset or group of the file at `path` (created when absent); everything already in it
/// is kept, an attribute of a name already set is replaced. An existing dataset name raises, as
/// `create_dataset` does.
#[pyfunction]
#[pyo3(signature = (
    path, arrays, attrs=None, *, compression=None, compression_opts=None, shuffle=false,
    chunks=None, threads=None, strings=None, dataset_attrs=None, groups=None
))]
#[allow(clippy::too_many_arguments)]
fn append_h5(
    py: Python<'_>,
    path: PathBuf,
    arrays: &Bound<'_, PyDict>,
    attrs: Option<&Bound<'_, PyDict>>,
    compression: Option<&str>,
    compression_opts: Option<&Bound<'_, PyAny>>,
    shuffle: bool,
    chunks: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    strings: Option<&Bound<'_, PyDict>>,
    dataset_attrs: Option<&Bound<'_, PyDict>>,
    groups: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let o = Options {
        compression,
        compression_opts,
        shuffle,
        chunks,
        threads,
    };
    let r = Request {
        mode: Mode::Add,
        drop_prefix: Vec::new(),
        drop: Vec::new(),
        arrays,
        attrs,
        strings,
        dataset_attrs,
        groups,
    };
    emit(py, (Some(&path), &path), &r, &o).map(drop)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rewrite_h5, m)?)?;
    m.add_function(wrap_pyfunction!(append_h5, m)?)
}
