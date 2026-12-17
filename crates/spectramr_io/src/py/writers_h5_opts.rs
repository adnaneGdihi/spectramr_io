//! The options `write_h5`, `rewrite_h5` and `append_h5` share: h5py's compression and chunk
//! arguments, `maxshape`, `groups`, and the file options `userblock_size`, `libver` and `swmr`.

use super::core::hdf5_writer::{FileOptions, Filters, Storage};
use super::writers::int_arg;
use super::writers_h5_attrs::{AttrValue, attr_values};
use pyo3::exceptions::{PyKeyError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyList, PyString};
use std::collections::HashMap;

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

/// The libver names whose files differ, oldest first: `v108` is the v1.8 object format, `v110`
/// and `latest` the v1.10 one (superblock 3). The newer names h5py takes (v112, v114, v200) write
/// the same bytes as v110 here, so they are refused rather than accepted as a no-op.
const LIBVER: [&str; 4] = ["earliest", "v108", "v110", "latest"];

fn bound_of(name: &Bound<'_, PyAny>) -> PyResult<usize> {
    let s: String = name.extract().map_err(|_| {
        PyValueError::new_err(
            "libver must be 'earliest', 'latest', a version name or a pair of them",
        )
    })?;
    LIBVER
        .iter()
        .position(|v| *v == s)
        .ok_or_else(|| PyValueError::new_err(format!(
                "libver {s:?} is not one of {LIBVER:?} (v112, v114 and v200 write the same file as v110)"
            )))
}

/// `File(..., userblock_size=, libver=, swmr=)`. The file is written in the v1.8 object format
/// (superblock 2), or superblock 3 when the low bound is v110 or later. `swmr=True` asserts the
/// file is one a SWMR reader opens, which needs superblock 3 (as libhdf5 does), and raises
/// otherwise; it changes no byte. A high bound of `earliest` would need the v0 superblock and
/// symbol tables, which are not written; v112, v114 and v200 raise (see [`LIBVER`]).
pub(super) fn file_options(
    userblock: Option<u64>,
    libver: Option<&Bound<'_, PyAny>>,
    swmr: bool,
) -> PyResult<FileOptions> {
    let (low, high) = match libver.filter(|l| !l.is_none()) {
        None => (0, LIBVER.len() - 1),
        Some(l) if l.is_instance_of::<PyString>() => (bound_of(l)?, LIBVER.len() - 1),
        Some(l) => {
            let pair: Vec<Bound<'_, PyAny>> = l.extract().map_err(|_| {
                PyTypeError::new_err("libver must be a name or a (low, high) pair of names")
            })?;
            let [lo, hi] = pair.as_slice() else {
                return Err(PyValueError::new_err("libver pairs are (low, high)"));
            };
            (bound_of(lo)?, bound_of(hi)?)
        }
    };
    if low > high {
        return Err(PyValueError::new_err(
            "libver: the low bound is above the high bound",
        ));
    }
    if high == 0 {
        return Err(PyValueError::new_err(
            "libver high bound 'earliest' needs the v0 superblock, which is not written; use v108 or later",
        ));
    }
    let v3 = low >= 2; // index of v110
    if swmr && !v3 {
        return Err(PyValueError::new_err(
            "swmr needs libver 'latest' (low bound v110 or later), as libhdf5 does",
        ));
    }
    Ok(FileOptions {
        userblock: userblock.unwrap_or(0),
        v3,
    })
}

/// `maxshape={key: (n or None, ...)}`: the largest extent of each axis, `None` unlimited.
pub(super) fn parse_maxshape(
    maxshape: Option<&Bound<'_, PyDict>>,
    arrays: &Bound<'_, PyDict>,
) -> PyResult<HashMap<String, Vec<Option<usize>>>> {
    let mut out = HashMap::new();
    for (k, v) in maxshape.into_iter().flat_map(|d| d.iter()) {
        if !arrays.contains(&k)? {
            return Err(PyKeyError::new_err(format!(
                "maxshape names {k}, which is not an array"
            )));
        }
        let shape: Vec<Option<usize>> = v.extract().map_err(|_| {
            PyTypeError::new_err(format!("maxshape of {k} must be a tuple of ints or None"))
        })?;
        out.insert(k.extract::<String>()?, shape);
    }
    Ok(out)
}

/// A resizable dataset is chunked: contiguous storage becomes h5py's guessed, unfiltered chunks.
pub(super) fn resizable(s: Storage) -> Storage {
    match s {
        Storage::Contiguous => Storage::Chunked {
            chunks: None,
            filters: Filters {
                shuffle: false,
                deflate: None,
            },
        },
        chunked => chunked,
    }
}

/// `groups=` (a dict `{path: {attr: value}}` or a list of paths): the group paths, and the
/// attributes of those that have any.
#[allow(clippy::type_complexity)]
pub(super) fn parse_groups(
    py: Python<'_>,
    groups: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Vec<String>, Vec<(String, Vec<AttrValue>)>)> {
    let (mut names, mut attrs) = (Vec::new(), Vec::new());
    let Some(g) = groups.filter(|g| !g.is_none()) else {
        return Ok((names, attrs));
    };
    if let Ok(d) = g.cast::<PyDict>() {
        for (k, v) in d.iter() {
            let name: String = k.extract()?;
            if !v.is_none() {
                let list = attr_values(py, Some(v.cast::<PyDict>()?))?;
                if !list.is_empty() {
                    attrs.push((name.clone(), list));
                }
            }
            names.push(name);
        }
    } else if g.is_instance_of::<PyList>() {
        names = g.extract()?;
    } else {
        return Err(PyTypeError::new_err(
            "groups must be a dict of path -> attributes or a list of paths",
        ));
    }
    Ok((names, attrs))
}
