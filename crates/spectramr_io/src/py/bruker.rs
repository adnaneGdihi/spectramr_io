//! Python shims of the Bruker ParaVision readers: raw scans (`core/bruker.rs`) and reconstructed
//! images (`core/bruker_image.rs`).

use super::core::bruker::Bruker;
use super::core::bruker_image::Image;
use super::core::plane_stack::Values;
use super::read::{Record, read_new, read_out, record, selector, to_py};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)`: the scans of a `fid` or `rawdata.<job>` as complex64 `[line, channel, sample]`,
/// in acquisition order. `path` is the file, or the experiment folder with `key` naming the file.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_bruker<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Bruker>(py, &path, &self::selector(selector, key))
}

/// [`read_bruker`] decoded straight into `out` (C-contiguous complex64 of the selection's shape).
#[pyfunction]
#[pyo3(signature = (path, key, out, selector=None))]
fn read_bruker_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<Bruker>(py, &path, &sel, out)
}

/// `(array, attrs)` of a `2dseq`: `[x, y, frame]` or `[x, y, z, frame]`, each frame times its slope
/// plus its offset in `float_dtype` (`"float64"`, the default, or `"float32"`). `rescale=False`
/// returns the stored numbers.
#[pyfunction]
#[pyo3(signature = (path, selector=None, rescale=true, float_dtype=None))]
fn read_bruker_2dseq<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
    rescale: bool,
    float_dtype: Option<&str>,
) -> PyResult<Record<'py>> {
    let sel = self::selector(selector, None);
    let image = py.detach(|| {
        let values = Values::parse(rescale, float_dtype)?;
        Image::open_with(&path, &sel, values)
    });
    record(py, image.map_err(|e| to_py("bruker_2dseq", e))?)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_bruker, m)?)?;
    m.add_function(wrap_pyfunction!(read_bruker_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_bruker_2dseq, m)?)
}
