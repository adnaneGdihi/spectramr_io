//! Python surface of the HDF5 writer (`core/hdf5_writer.rs`): h5py's `create_dataset` options
//! the owners pass (`compression="gzip"`, `compression_opts`, `shuffle`, `chunks`), dataset paths
//! with intermediate groups, either byte order, and root attributes of h5py's scalar and array
//! types. Arrays are borrowed, never copied; the GIL is released for the write, which is
//! in place or, with `atomic=True`, published through `core/publish.rs`.

use super::core::dtype::DType;
use super::core::hdf5_writer::{self, Attr, Contents, Dataset, Filters, Storage, Text};
use super::core::publish::{Sink, write_to};
use super::plane::err;
use super::writers::{int_arg, threads_arg};
use super::writers_files::borrow;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyString};
use std::collections::HashMap;
use std::path::PathBuf;

/// h5py's `DEFAULT_GZIP`.
const DEFAULT_GZIP: i64 = 4;

/// `(compression, compression_opts, shuffle)` as h5py's `fill_dcpl` reads them.
fn filters(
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
enum Chunks {
    Default,
    Guess,
    Given(HashMap<String, Vec<usize>>),
}

fn parse_chunks(chunks: Option<&Bound<'_, PyAny>>, arrays: &Bound<'_, PyDict>) -> PyResult<Chunks> {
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
fn storage(key: &str, chunks: &Chunks, f: Option<Filters>) -> Storage {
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
/// order) and `f.attrs[k] = v` per `str` attribute (`atomic`: published through a temp sibling).
#[pyfunction]
#[pyo3(signature = (
    path, arrays, *, compression=None, compression_opts=None, shuffle=false, chunks=None,
    attrs=None, threads=None, atomic=false, strings=None, dataset_attrs=None, filtered=None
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
    atomic: bool,
    strings: Option<&Bound<'_, PyDict>>,
    dataset_attrs: Option<&Bound<'_, PyDict>>,
    filtered: Option<Vec<String>>,
) -> PyResult<()> {
    let f = filters(compression, compression_opts, shuffle)?;
    let chunks = parse_chunks(chunks, arrays)?;
    let threads = threads_arg(threads)?;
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
    hdf5_writer::check(&datasets, &pairs).map_err(err)?;
    py.detach(|| {
        write_to(&path, Sink::atomic(atomic), |out| {
            hdf5_writer::write_with(out, &contents, threads)
        })
    })
    .map_err(err)
}

/// `strings={name: str | bytes}`: scalar variable-length string datasets, UTF-8 for `str`.
fn string_values(strings: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<(String, Vec<u8>, bool)>> {
    let mut out = Vec::new();
    for (k, v) in strings.into_iter().flat_map(|d| d.iter()) {
        let k: String = k.extract()?;
        if let Ok(s) = v.cast_exact::<PyString>() {
            out.push((k, s.to_str()?.as_bytes().to_vec(), true));
        } else if let Ok(b) = v.cast::<PyBytes>() {
            out.push((k, b.as_bytes().to_vec(), false));
        } else {
            return Err(PyTypeError::new_err(format!(
                "string dataset {k}: str or bytes, not {}",
                v.get_type().name()?
            )));
        }
    }
    Ok(out)
}

/// An attribute value owned for the write: text bytes or a numeric array's C-order bytes.
enum AttrValue {
    Text(String, Vec<u8>, bool),
    Texts(String, Vec<Vec<u8>>),
    Data(String, DType, bool, Vec<usize>, Vec<u8>),
}

impl AttrValue {
    fn attr(&self) -> (&str, Attr<'_>) {
        match self {
            AttrValue::Text(k, v, utf8) => (
                k,
                Attr::Text {
                    value: v,
                    utf8: *utf8,
                },
            ),
            AttrValue::Texts(k, v) => (
                k,
                Attr::Texts {
                    values: v,
                    utf8: true,
                },
            ),
            AttrValue::Data(k, dtype, big, shape, bytes) => (
                k,
                Attr::Data {
                    dtype: *dtype,
                    big: *big,
                    shape,
                    bytes,
                },
            ),
        }
    }
}

/// h5py's `attrs[k] = v`: `str` as UTF-8 and `bytes` as ASCII variable-length strings, anything
/// else through `numpy.asarray` as a numeric scalar or array; h5py's refusals for the rest.
fn attr_values(py: Python<'_>, attrs: Option<&Bound<'_, PyDict>>) -> PyResult<Vec<AttrValue>> {
    let asarray = py.import("numpy")?.getattr("asarray")?;
    let mut out = Vec::new();
    for (k, v) in attrs.into_iter().flat_map(|a| a.iter()) {
        let k: String = k.extract()?;
        if let Ok(s) = v.cast_exact::<PyString>() {
            out.push(AttrValue::Text(k, s.to_str()?.as_bytes().to_vec(), true));
            continue;
        }
        if let Ok(b) = v.cast_exact::<PyBytes>() {
            out.push(AttrValue::Text(k, b.as_bytes().to_vec(), false));
            continue;
        }
        let a = asarray.call1((v,))?;
        let kind: String = a.getattr("dtype")?.getattr("kind")?.extract()?;
        let ndim: usize = a.getattr("ndim")?.extract()?;
        if kind == "U" && ndim == 1 {
            // h5py stores a list of str as a 1-D variable-length UTF-8 string attribute.
            let items: Vec<String> = a.call_method0("tolist")?.extract()?;
            out.push(AttrValue::Texts(
                k,
                items.into_iter().map(String::into_bytes).collect(),
            ));
            continue;
        }
        let dt = a.getattr("dtype")?.repr()?;
        match kind.as_str() {
            "O" => {
                return Err(PyTypeError::new_err(format!(
                    "Object dtype {dt} has no native HDF5 equivalent"
                )));
            }
            "U" => {
                return Err(PyTypeError::new_err(format!(
                    "No conversion path for dtype: {dt}"
                )));
            }
            "S" | "V" | "M" | "m" => {
                return Err(PyTypeError::new_err(format!(
                    "attribute {k}: {dt} values are not written natively"
                )));
            }
            _ => {}
        }
        let b = borrow(&k, &a)?;
        if b.big && b.view.item() > 1 {
            // h5py writes it, but the native reader refuses a file carrying one.
            return Err(PyValueError::new_err(format!(
                "attribute {k} is big-endian; the native HDF5 reader reads little-endian attributes only"
            )));
        }
        let mut bytes = vec![0u8; b.view.len() * b.view.item()];
        b.view.gather(0, &mut bytes);
        out.push(AttrValue::Data(
            k,
            b.dtype,
            b.big,
            b.view.shape().to_vec(),
            bytes,
        ));
    }
    Ok(out)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_h5, m)?)
}
