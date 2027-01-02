//! Python shims of the TWIX reader: the measurement is named by `key` (an index; the last one
//! when `None`), the selection indexes the imaging lines.

use super::core::twix::Twix;
use super::core::twix_header;
use super::core::twix_pmu;
use super::read::{Record, dict, read_new, read_out, selector, to_py};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)`: the imaging lines of a `.dat` as complex64 `[line, channel, sample]`.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_twix<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Twix>(py, &path, &self::selector(selector, key))
}

/// [`read_twix`] decoded straight into `out` (C-contiguous complex64 of the selection's shape).
#[pyfunction]
#[pyo3(signature = (path, key, out, selector=None))]
fn read_twix_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<Twix>(py, &path, &sel, out)
}

/// `dataclasses.asdict(parse_twix_header(path))`: the protocol header of the imaging measurement
/// (the last of a multiraid file), read without any k-space.
#[pyfunction]
fn read_twix_header<'py>(py: Python<'py>, path: PathBuf) -> PyResult<Bound<'py, PyDict>> {
    let attrs = py
        .detach(|| twix_header::header(&path))
        .map_err(|e| to_py("twix", e))?;
    dict(py, &attrs)
}

/// The ECG, pulse and respiratory signals of a measurement (`key` as in `read_twix`) and its ECG
/// triggers, in ticks of `tick_ms` on the clock of `line_timestamp`: `signals[name]` holds
/// `timestamp`, the raw `value`, `mark` and `period_ms`. Layout and units: docs/readers.md.
#[pyfunction]
#[pyo3(signature = (path, key=None))]
fn read_twix_pmu<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let attrs = py
        .detach(|| twix_pmu::read(&path, key))
        .map_err(|e| to_py("twix", e))?;
    dict(py, &attrs)
}

/// `(version, n_scans)` of `detect_twix_version`: `("vd", measurements)` or `("vb", 1)`.
#[pyfunction]
fn detect_twix_version(py: Python<'_>, path: PathBuf) -> PyResult<(&'static str, u32)> {
    let found = py
        .detach(|| twix_header::detect(&super::core::staged::open(&path)?, &path))
        .map_err(|e| to_py("twix", e))?;
    Ok((if found.0 { "vd" } else { "vb" }, found.1))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_twix_header, m)?)?;
    m.add_function(wrap_pyfunction!(detect_twix_version, m)?)?;
    m.add_function(wrap_pyfunction!(read_twix, m)?)?;
    m.add_function(wrap_pyfunction!(read_twix_pmu, m)?)?;
    m.add_function(wrap_pyfunction!(read_twix_into, m)?)
}
