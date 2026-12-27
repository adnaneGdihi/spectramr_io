//! Python shims of the ISMRMRD reader: `include` names the non-imaging categories to keep.

use super::core::ismrmrd::Ismrmrd;
use super::core::ismrmrd_flags::{exclusion, is_kept, is_reversed_or_compressed};
use super::core::ismrmrd_header::header_fields;
use super::core::reader::Reader;
use super::read::{Record, dict, read_src_out, record, selector, to_py};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::{Path, PathBuf};

fn open(
    py: Python<'_>,
    path: &Path,
    group: Option<&str>,
    sel: Option<&Bound<'_, PyAny>>,
    include: Option<Vec<String>>,
) -> PyResult<Ismrmrd> {
    let sel = selector(sel, group);
    let include = include.unwrap_or_default();
    py.detach(|| Ismrmrd::open_with(path, &sel, &include))
        .map_err(|e| to_py(Ismrmrd::FORMAT, e))
}

/// `(kspace, record)`: the imaging acquisitions of ISMRMRD group `group` (the file's only one
/// when `None`) as complex64 `[acquisition, channel, sample]`, cropped by discard_pre/post and
/// indexed by `selector`. `include` adds non-imaging categories (`"noise"`, `"calibration"`, ...).
#[pyfunction]
#[pyo3(signature = (path, group=None, selector=None, include=None))]
fn read_ismrmrd<'py>(
    py: Python<'py>,
    path: PathBuf,
    group: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
    include: Option<Vec<String>>,
) -> PyResult<Record<'py>> {
    let src = open(py, &path, group, selector, include)?;
    record(py, src)
}

/// [`read_ismrmrd`] decoded into `out` (C-contiguous complex64 of the selection's shape); the
/// group comes before `out`, as the key does in `read_hdf5_into`.
#[pyfunction]
#[pyo3(signature = (path, group, out, selector=None, include=None))]
fn read_ismrmrd_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    group: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
    include: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyDict>> {
    let src = open(py, &path, group, selector, include)?;
    read_src_out(py, src, out)
}

/// The distinct `idx.slice` of the kept acquisitions, ascending: the items the `ismrmrd` source
/// serves for `path`. Reads the head table only; a slice holding a series is refused.
#[pyfunction]
#[pyo3(signature = (path, group=None, include=None))]
fn ismrmrd_slices(
    py: Python<'_>,
    path: PathBuf,
    group: Option<&str>,
    include: Option<Vec<String>>,
) -> PyResult<Vec<u16>> {
    let src = open(py, &path, group, None, include)?;
    let name = path.to_string_lossy().into_owned();
    py.detach(move || src.slices(&name))
        .map_err(|e| to_py(Ismrmrd::FORMAT, e))
}

/// `(imaging, reversed_or_compressed)` of an acquisition's flag word, by the reader's rules with
/// nothing included.
#[pyfunction]
fn ismrmrd_flags(flags: u64) -> PyResult<(bool, bool)> {
    let excluded = exclusion(&[]).map_err(|e| to_py(Ismrmrd::FORMAT, e))?;
    Ok((is_kept(flags, excluded), is_reversed_or_compressed(flags)))
}

/// The ISMRMRD XML header text as a dict: the reader's scalars of `<encoding>` number `encoding`
/// plus vendor, receiver channels, slice geometry, echo train, sequence name, averages and
/// bandwidth. An element absent from the header is `None`; malformed XML or a value that is not
/// a number raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (xml, encoding=0))]
fn ismrmrd_header<'py>(
    py: Python<'py>,
    xml: &str,
    encoding: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let attrs = py
        .detach(|| header_fields(xml, encoding))
        .map_err(|e| to_py(Ismrmrd::FORMAT, e))?;
    dict(py, &attrs)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(ismrmrd_flags, m)?)?;
    m.add_function(wrap_pyfunction!(ismrmrd_header, m)?)?;
    m.add_function(wrap_pyfunction!(ismrmrd_slices, m)?)?;
    m.add_function(wrap_pyfunction!(read_ismrmrd, m)?)?;
    m.add_function(wrap_pyfunction!(read_ismrmrd_into, m)?)
}
