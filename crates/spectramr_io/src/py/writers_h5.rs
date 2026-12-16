//! Python surface of the HDF5 writer (`core/hdf5_writer.rs`): h5py's `create_dataset` options
//! the owners pass (`compression="gzip"`, `compression_opts`, `shuffle`, `chunks`, `maxshape`),
//! dataset paths with intermediate and empty groups, either byte order, structured, fixed-string
//! and variable-length element types, attributes on the root, groups and datasets, and the file
//! options `userblock_size`, `libver` and `swmr`. Numeric arrays are borrowed, never copied; the
//! GIL is released for the write, which is published through `core/publish.rs`. File I/O is
//! host-only: there is no device path.

use super::core::hdf5_writer::{self, Attr, Contents, Dataset, Extra, Text};
use super::core::publish::publish;
use super::plane::err;
use super::writers_files::{Borrowed, borrow};
use super::writers_h5_attrs::{AttrValue, attr_values, string_values};
use super::writers_h5_build::{from_item, thread_count, typed_views};
use super::writers_h5_opts::{
    file_options, filters, parse_chunks, parse_groups, parse_maxshape, resizable, storage,
};
use super::writers_h5_types::{Typed, is_typed, typed};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::HashSet;
use std::path::PathBuf;

/// One array of the call: numeric (borrowed as it is) or of a type the typed path repacks.
pub(super) enum Item<'a, 'py> {
    Plain(Borrowed<'a>),
    Typed(Typed<'py>),
}

pub(super) fn item<'a, 'py>(
    py: Python<'py>,
    k: &str,
    v: &'a Bound<'py, PyAny>,
) -> PyResult<Item<'a, 'py>> {
    match v.getattr("dtype") {
        Ok(d) if is_typed(&d)? => typed(py, k, v).map(Item::Typed),
        _ => borrow(k, v).map(Item::Plain),
    }
}

/// `h5py.File(path, "w", **file options)` with `create_dataset(key, data=a, **options)` per array
/// (dict order), `create_group` per `groups` entry, `f.attrs[k] = v` per root attribute and
/// `f[name].attrs[k] = v` per `dataset_attrs` entry, published through a temp sibling.
/// `libver` takes `earliest`/`v108` (superblock 2) and `v110`/`latest` (superblock 3) names or a
/// (low, high) pair; a high bound of `earliest` (superblock 0, symbol tables) is refused, as are
/// v112/v114/v200, which would write the same file as v110. `swmr=True` requires superblock 3.
#[pyfunction]
#[pyo3(signature = (
    path, arrays, *, compression=None, compression_opts=None, shuffle=false, chunks=None,
    attrs=None, threads=None, strings=None, dataset_attrs=None, filtered=None, maxshape=None,
    groups=None, userblock_size=None, libver=None, swmr=false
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
    maxshape: Option<&Bound<'_, PyDict>>,
    groups: Option<&Bound<'_, PyAny>>,
    userblock_size: Option<u64>,
    libver: Option<&Bound<'_, PyAny>>,
    swmr: bool,
) -> PyResult<()> {
    let options = file_options(userblock_size, libver, swmr)?;
    let f = filters(compression, compression_opts, shuffle)?;
    let chunks = parse_chunks(chunks, arrays)?;
    let maxes = parse_maxshape(maxshape, arrays)?;
    let threads = thread_count(threads)?;
    let (owned, fixed) = string_values(py, strings)?;
    let mut items: Vec<(String, Bound<'_, PyAny>)> = arrays
        .iter()
        .map(|(k, v)| Ok((k.extract::<String>()?, v)))
        .collect::<PyResult<_>>()?;
    items.extend(fixed);
    let filtered: Option<HashSet<String>> = filtered.map(|ks| ks.into_iter().collect());
    let mut stored = Vec::with_capacity(items.len());
    for (k, v) in &items {
        // `filtered` names the keys the compression applies to; the others are stored plain.
        let fk = f.filter(|_| filtered.as_ref().is_none_or(|ks| ks.contains(k)));
        let s = match maxes.contains_key(k) {
            true => resizable(storage(k, &chunks, fk)),
            false => storage(k, &chunks, fk),
        };
        stored.push((item(py, k, v)?, s));
    }
    let views = typed_views(&stored)?;
    let mut extras: Vec<Extra> = Vec::new();
    let datasets: Vec<Dataset> = items
        .iter()
        .zip(stored.iter().zip(&views))
        .map(|((k, _), (entry, view))| {
            let max = maxes.get(k).map(Vec::as_slice);
            from_item(k, entry, view, max, &mut extras)
        })
        .collect();
    let values = attr_values(py, attrs)?;
    let pairs: Vec<(&str, Attr)> = values.iter().map(AttrValue::attr).collect();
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
    let (group_names, group_attrs) = parse_groups(py, groups)?;
    per_object.extend(group_attrs);
    let object_attrs: Vec<(&str, Vec<(&str, Attr)>)> = per_object
        .iter()
        .map(|(k, vs)| (k.as_str(), vs.iter().map(AttrValue::attr).collect()))
        .collect();
    let group_refs: Vec<&str> = group_names.iter().map(String::as_str).collect();
    let contents = Contents {
        datasets: &datasets,
        strings: &texts,
        attrs: &pairs,
        object_attrs: &object_attrs,
        groups: &group_refs,
        extras: &extras,
        options,
    };
    // Checked before the temp file exists; the write uses what the check decided.
    let plan = hdf5_writer::plan(&contents).map_err(err)?;
    py.detach(|| publish(&path, |out| hdf5_writer::write_plan(out, &plan, threads)))
        .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_h5, m)?)
}
