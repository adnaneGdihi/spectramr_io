//! Python shims of the ISMRMRD reader: `include` names the non-imaging categories to keep.

use super::core::ismrmrd::Ismrmrd;
use super::core::reader::Reader;
use super::read::{Record, read_src_out, record, selector, to_py};
use pyo3::exceptions::PyValueError;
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
    read_src_out(py, src, out, PyValueError::new_err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_ismrmrd, m)?)?;
    m.add_function(wrap_pyfunction!(read_ismrmrd_into, m)?)
}
