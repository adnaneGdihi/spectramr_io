//! Python surface of the HDF5 copy-through rewrite and append (`core/hdf5_copy.rs`):
//! `rewrite_h5` is h5py's "copy every member into a new file, replacing some and dropping
//! others"; `append_h5` is `h5py.File(path, "a")` adding datasets and attributes. Both read the
//! source whole, then write one file published through `core/publish.rs`.

use super::core::gzip_writer::MAX_THREADS;
use super::core::hdf5_copy::{Node, Owned, Selection, Tree, Value, read_tree};
use super::core::hdf5_writer::{self, Attr, Contents, Dataset, Storage, Text};
use super::core::publish::publish;
use super::core::scoped_par;
use super::core::strided::View;
use super::plane::err;
use super::writers::threads_arg;
use super::writers_files::{Borrowed, borrow};
use super::writers_h5::{filters, parse_chunks, storage};
use super::writers_h5_attrs::{AttrValue, attr_values};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString, PyTuple};
use std::path::{Path, PathBuf};

fn attr_of(o: &Owned) -> (&str, Attr<'_>) {
    match o {
        Owned::Text(n, v, utf8) => (
            n,
            Attr::Text {
                value: v,
                utf8: *utf8,
            },
        ),
        Owned::Texts(n, v, utf8) => (
            n,
            Attr::Texts {
                values: v,
                utf8: *utf8,
            },
        ),
        Owned::Data(n, dtype, shape, bytes) => (
            n,
            Attr::Data {
                dtype: *dtype,
                big: false,
                shape,
                bytes,
            },
        ),
    }
}

/// `drop_prefix`: one `str` or a sequence of them.
fn prefixes(obj: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<String>> {
    let bad = || PyTypeError::new_err("drop_prefix must be a str or a sequence of str");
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

struct Options<'a, 'py> {
    compression: Option<&'a str>,
    compression_opts: Option<&'a Bound<'py, PyAny>>,
    shuffle: bool,
    chunks: Option<&'a Bound<'py, PyAny>>,
    threads: Option<&'a Bound<'py, PyAny>>,
}

enum Mode {
    Replace,
    Add,
}

fn emit(
    py: Python<'_>,
    (src, dst): (Option<&Path>, &Path),
    arrays: &Bound<'_, PyDict>,
    (mode, drop, attrs): (Mode, Vec<String>, Option<&Bound<'_, PyDict>>),
    o: &Options<'_, '_>,
) -> PyResult<Vec<String>> {
    let f = filters(o.compression, o.compression_opts, o.shuffle)?;
    let chunks = parse_chunks(o.chunks, arrays)?;
    let threads = match o.threads {
        None => scoped_par::threads()
            .map_err(|e| err(e.into()))?
            .min(MAX_THREADS),
        t => threads_arg(t)?,
    };
    let items: Vec<(String, Bound<'_, PyAny>)> = arrays
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v)))
        .collect::<PyResult<_>>()?;
    let names: Vec<&str> = items.iter().map(|(k, _)| k.as_str()).collect();
    let replace: &[&str] = if matches!(mode, Mode::Replace) {
        &names
    } else {
        &[]
    };
    let tree = match src.filter(|p| p.exists()) {
        Some(p) => py
            .detach(|| {
                read_tree(
                    p,
                    &Selection {
                        drop_prefix: &drop,
                        replace,
                    },
                )
            })
            .map_err(err)?,
        None if matches!(mode, Mode::Replace) => {
            return Err(err(super::core::error::Error::Io(format!(
                "{}: No such file or directory",
                src.map_or_else(String::new, |p| p.display().to_string())
            ))));
        }
        None => Tree::default(),
    };
    if matches!(mode, Mode::Add) {
        for k in &names {
            let clash = tree.nodes.iter().find(|n| {
                n.name == *k
                    || n.name.starts_with(&format!("{k}/"))
                    || k.starts_with(&format!("{}/", n.name))
            });
            if let Some(n) = clash {
                return Err(PyValueError::new_err(format!(
                    "arrays names {k:?}, which clashes with the existing {:?}; append adds new datasets only",
                    n.name
                )));
            }
        }
    }
    let borrowed: Vec<(Borrowed<'_>, Storage)> = items
        .iter()
        .map(|(k, v)| Ok((borrow(k, v)?, storage(k, &chunks, f))))
        .collect::<PyResult<_>>()?;
    let views: Vec<Option<View<'_>>> = tree
        .nodes
        .iter()
        .map(array_view)
        .collect::<Result<_, _>>()
        .map_err(err)?;
    let new = |k: &str| items.iter().position(|(n, _)| n == k);
    let mut datasets: Vec<Dataset> = Vec::new();
    let mut texts: Vec<Text> = Vec::new();
    for (n, view) in tree.nodes.iter().zip(&views) {
        match (&n.value, view) {
            (Value::Array { dtype, storage, .. }, Some(v)) => datasets.push(Dataset {
                name: &n.name,
                view: v,
                dtype: *dtype,
                big: false,
                storage: storage.clone(),
            }),
            (Value::Text(value, utf8), _) => texts.push(Text {
                name: &n.name,
                value,
                utf8: *utf8,
            }),
            _ => {
                let i = new(&n.name).expect("a replaced node names a replacement");
                let (b, s) = &borrowed[i];
                datasets.push(Dataset {
                    name: &n.name,
                    view: &b.view,
                    dtype: b.dtype,
                    big: b.big,
                    storage: s.clone(),
                });
            }
        }
    }
    if matches!(mode, Mode::Add) {
        for ((k, _), (b, s)) in items.iter().zip(&borrowed) {
            datasets.push(Dataset {
                name: k,
                view: &b.view,
                dtype: b.dtype,
                big: b.big,
                storage: s.clone(),
            });
        }
    }
    let user: Vec<AttrValue> = attr_values(py, attrs)?;
    let mut pairs: Vec<(&str, Attr)> = tree
        .attrs
        .iter()
        .filter(|a| !user.iter().any(|u| u.attr().0 == a.name()))
        .map(attr_of)
        .collect();
    pairs.extend(user.iter().map(AttrValue::attr));
    let per_object: Vec<(&str, Vec<(&str, Attr)>)> = tree
        .nodes
        .iter()
        .filter(|n: &&Node| !n.attrs.is_empty())
        .map(|n| (n.name.as_str(), n.attrs.iter().map(attr_of).collect()))
        .collect();
    let contents = Contents {
        datasets: &datasets,
        strings: &texts,
        attrs: &pairs,
        object_attrs: &per_object,
    };
    let plan = hdf5_writer::plan(&contents).map_err(err)?;
    py.detach(|| publish(dst, |out| hdf5_writer::write_plan(out, &plan, threads)))
        .map_err(err)?;
    Ok(tree.dropped)
}

fn array_view(n: &Node) -> super::core::error::Result<Option<View<'_>>> {
    match &n.value {
        Value::Array {
            dtype,
            shape,
            bytes,
            ..
        } => View::contiguous(bytes, shape.clone(), dtype.size()).map(Some),
        _ => Ok(None),
    }
}

/// Copy `src` to `dst` as h5py's `File.copy` of every member would, except: top-level members
/// whose name starts with a `drop_prefix` are left out (their names are returned), the datasets
/// named in `replace` (`{path: array}`, written with `compression`/`chunks`/`shuffle`) take their
/// attributes from the original, and `attrs` are set on the root over the source's. `src` and
/// `dst` may be the same path.
#[pyfunction]
#[pyo3(signature = (
    src, dst, *, replace=None, drop_prefix=None, attrs=None, compression=None,
    compression_opts=None, shuffle=false, chunks=None, threads=None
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
) -> PyResult<Vec<String>> {
    let empty = PyDict::new(py);
    let drop = prefixes(drop_prefix)?;
    let o = Options {
        compression,
        compression_opts,
        shuffle,
        chunks,
        threads,
    };
    emit(
        py,
        (Some(&src), &dst),
        replace.unwrap_or(&empty),
        (Mode::Replace, drop, attrs),
        &o,
    )
}

/// `h5py.File(path, "a")`: add the datasets in `arrays` and set `attrs` on the root of the file
/// at `path` (created when absent); everything already in it is kept. An existing dataset name
/// raises, as `create_dataset` does.
#[pyfunction]
#[pyo3(signature = (
    path, arrays, attrs=None, *, compression=None, compression_opts=None, shuffle=false,
    chunks=None, threads=None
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
) -> PyResult<()> {
    let o = Options {
        compression,
        compression_opts,
        shuffle,
        chunks,
        threads,
    };
    emit(
        py,
        (Some(&path), &path),
        arrays,
        (Mode::Add, Vec::new(), attrs),
        &o,
    )
    .map(drop)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rewrite_h5, m)?)?;
    m.add_function(wrap_pyfunction!(append_h5, m)?)
}
