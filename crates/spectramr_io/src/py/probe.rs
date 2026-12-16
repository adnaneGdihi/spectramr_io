//! Python shims of the metadata probes (`core/hdf5_list.rs`): listing, key test, attributes and
//! string datasets of an HDF5 file, and the member listing of an `.npz`. Each opens through `hdf5::open_probe`, so no handle stays
//! cached after the call, and runs with the GIL released.

use super::buffer::src_of;
use super::core::dicom_elements as dicom_probe;
use super::core::error::Error;
use super::core::hdf5::{self, Open};
use super::core::hdf5_info;
use super::core::hdf5_key;
use super::core::hdf5_list;
use super::core::hdf5_strings;
use super::core::npz_list;
use super::core::reader::Attr;
use super::read::{attr, str_array, to_py};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn opened(path: &str) -> Result<Arc<Open>, Error> {
    if !Path::new(path).exists() {
        return Err(Error::Io(format!("{path}: No such file or directory")));
    }
    hdf5::open_probe(path)
}

fn err(e: Error) -> PyErr {
    to_py("hdf5", e)
}

/// `[(name, kind, shape, dtype)]` of the groups and datasets directly under `group`, in h5py's
/// iteration order; `kind` is `"group"` or `"dataset"`, `dtype` a numpy dtype or `None`.
#[pyfunction]
#[pyo3(signature = (path, group="/"))]
fn hdf5_members<'py>(py: Python<'py>, path: &str, group: &str) -> PyResult<Bound<'py, PyAny>> {
    let found = py
        .detach(|| hdf5_list::members(&*opened(path)?, group))
        .map_err(err)?;
    let rows = found.into_iter().map(|m| {
        let kind = if m.group { "group" } else { "dataset" };
        let shape = m.shape.iter().map(|&n| Attr::Int(n as i64)).collect();
        Attr::Tuple(vec![
            Attr::Str(m.name),
            kind.into(),
            Attr::Tuple(shape),
            m.dtype.map_or(Attr::None, Attr::Dtype),
        ])
    });
    attr(py, &Attr::List(rows.collect()))
}

/// h5py's `key in h5py.File(path)` for groups and datasets.
#[pyfunction]
fn hdf5_contains(py: Python<'_>, path: &str, key: &str) -> PyResult<bool> {
    py.detach(|| hdf5_list::contains(&*opened(path)?, key))
        .map_err(err)
}

/// `dict(obj.attrs)` of the group or dataset at `name` (the root for `"/"`); a string-array
/// attribute is a list, or h5py's array with `arrays=True`.
#[pyfunction]
#[pyo3(signature = (path, name="/", arrays=false))]
fn hdf5_attrs<'py>(
    py: Python<'py>,
    path: &str,
    name: &str,
    arrays: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let found = py
        .detach(|| hdf5_list::attrs(&*opened(path)?, name))
        .map_err(err)?;
    let Attr::Dict(items) = found else {
        return attr(py, &found);
    };
    let d = PyDict::new(py);
    for (k, v) in items {
        // h5py hands a scalar back as a numpy scalar of the stored dtype, not a Python number.
        let value = match v {
            Attr::Scalar(dt, b) => {
                attr(py, &Attr::Array(dt, Vec::new(), b))?.get_item(PyTuple::empty(py))?
            }
            Attr::Bytes(b) => np_bytes(py, &b)?,
            Attr::Strs {
                shape,
                width,
                text,
                items,
                ..
            } if arrays => str_array(py, &shape, width, text, &items)?,
            v => attr(py, &v)?,
        };
        d.set_item(k, value)?;
    }
    Ok(d.into_any())
}

/// What `name` is: kind, shape, `maxshape`, dtype spec (a numpy spelling, a compound as numpy's
/// dict form, `("vlen", inner)`), layout, chunks, chunk index, filters, h5py's `compression`,
/// `compression_opts`, `shuffle` and `fletcher32`. No data is read.
#[pyfunction]
#[pyo3(name = "hdf5_info")]
fn hdf5_describe<'py>(py: Python<'py>, path: &str, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let found = py
        .detach(|| hdf5_info::info(&*opened(path)?, name))
        .map_err(err)?;
    attr(py, &found)
}

/// The links of group `group`: `[{name, kind, target, file, address}]`, `kind` being `hard`,
/// `soft` or `external` (two hard links of one object share an `address`).
#[pyfunction]
#[pyo3(signature = (path, group="/"))]
fn hdf5_links<'py>(py: Python<'py>, path: &str, group: &str) -> PyResult<Bound<'py, PyAny>> {
    let found = py
        .detach(|| hdf5_info::link_list(&*opened(path)?, group))
        .map_err(err)?;
    attr(py, &found)
}

/// `(spec, shape, bytes)` of a dataset of a fixed-size type: compound, array member or
/// fixed-length string records in file order.
#[pyfunction]
fn hdf5_records<'py>(py: Python<'py>, path: &str, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let found = py
        .detach(|| hdf5_info::records(&*opened(path)?, key))
        .map_err(err)?;
    attr(py, &found)
}

/// `(item spec, shape, [bytes])` of a dataset of variable-length sequences.
#[pyfunction]
fn hdf5_vlen<'py>(py: Python<'py>, path: &str, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let found = py
        .detach(|| hdf5_info::vlen_values(&*opened(path)?, key))
        .map_err(err)?;
    attr(py, &found)
}

/// `f[key][()]` of a string dataset: scalar `bytes` (variable length) or `numpy.bytes_` (fixed);
/// otherwise an object array of `bytes` or an `S{n}` array.
#[pyfunction]
fn hdf5_string<'py>(py: Python<'py>, path: &str, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let (array, (bytes, fixed)) = py
        .detach(|| {
            let open = opened(path)?;
            match hdf5_strings::string_array(&open, key)? {
                Some(a) => Ok((Some(a), Default::default())),
                None => Ok((None, hdf5_list::string_bytes(&open, key)?)),
            }
        })
        .map_err(err)?;
    if let Some(Attr::Strs {
        shape,
        width,
        text,
        items,
        ..
    }) = array
    {
        return str_array(py, &shape, width, text, &items);
    }
    if fixed {
        return np_bytes(py, &bytes);
    }
    Ok(PyBytes::new(py, &bytes).into_any())
}

/// numpy's `bytes_`, the type h5py hands back for a fixed-length string.
fn np_bytes<'py>(py: Python<'py>, b: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    py.import("numpy")?
        .getattr("bytes_")?
        .call1((PyBytes::new(py, b),))
}

/// `[(name, shape, dtype)]` of an `.npz` in archive order (`core/npz_list.rs`); `shape` and
/// `dtype` are `None` for a member without a plain npy header.
#[pyfunction]
fn npz_members<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyAny>> {
    let rows = py
        .detach(|| npz_list::members(&path))
        .map_err(|e| to_py("npz", e))?;
    let rows = rows.into_iter().map(|(name, shape, descr)| {
        let shape = shape.map_or(Attr::None, |s| {
            Attr::Tuple(s.iter().map(|&n| Attr::Int(n as i64)).collect())
        });
        Attr::Tuple(vec![
            Attr::Str(name),
            shape,
            descr.map_or(Attr::None, Attr::Dtype),
        ])
    });
    attr(py, &Attr::List(rows.collect()))
}

/// `{name: value}` of the DICOM elements named by keyword or `"(gggg,eeee)"`, parsed up to
/// PixelData and never past it (`core/dicom_elements.rs`); an absent element is `None`. `src` is
/// a path or a bytes-like buffer; `force=True` is pydicom's: a missing preamble, `DICM` or file
/// meta group is accepted (`core/dicom_bytes.rs`), and sequences and binary VRs still raise.
#[pyfunction]
#[pyo3(signature = (src, names, force=false))]
fn dicom_elements<'py>(
    py: Python<'py>,
    src: &Bound<'py, PyAny>,
    names: Vec<String>,
    force: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let src = src_of(src)?;
    let found = py.detach(|| dicom_probe::elements(&src, &names, force));
    attr(py, &Attr::Dict(found.map_err(|e| to_py("dicom", e))?))
}

/// `list(h5py.File(path).keys())`: the root's groups and datasets in h5py's order.
#[pyfunction]
fn list_h5_keys(py: Python<'_>, path: PathBuf) -> PyResult<Vec<String>> {
    py.detach(|| hdf5_key::list_keys(&path)).map_err(err)
}

/// The owner's `_resolve_h5_tensor_key(path, list(f.keys()), preferences)`: the lone root key,
/// else the first of `preferences` present, else `ValueError` naming every key.
#[pyfunction]
fn resolve_h5_key(py: Python<'_>, path: PathBuf, preferences: Vec<String>) -> PyResult<String> {
    py.detach(|| hdf5_key::resolve_key(&path, &preferences))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(list_h5_keys, m)?)?;
    m.add_function(wrap_pyfunction!(resolve_h5_key, m)?)?;
    m.add_function(wrap_pyfunction!(dicom_elements, m)?)?;
    m.add_function(wrap_pyfunction!(npz_members, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_members, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_contains, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_attrs, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_string, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_describe, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_links, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_records, m)?)?;
    m.add_function(wrap_pyfunction!(hdf5_vlen, m)?)
}
