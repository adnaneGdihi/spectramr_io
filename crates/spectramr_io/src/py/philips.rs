//! Python shims of the Philips readers: exported raw data (`core/philips.rs`) and reconstructed
//! images (`core/parrec.rs`).

use super::core::parrec::{ParRec, Scaling};
use super::core::philips::Philips;
use super::core::plane_stack::Values;
use super::read::{Record, read_new, read_out, record, selector, to_py};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// `(array, attrs)`: the vectors of type `key` (`"STD"` when `None`) of a `.list`/`.data` pair as
/// complex64 `[line, channel, sample]`, in list order. `path` is either file or their stem.
#[pyfunction]
#[pyo3(signature = (path, key=None, selector=None))]
fn read_philips<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Record<'py>> {
    read_new::<Philips>(py, &path, &self::selector(selector, key))
}

/// [`read_philips`] decoded straight into `out` (C-contiguous complex64 of the selection's shape).
#[pyfunction]
#[pyo3(signature = (path, key, out, selector=None))]
fn read_philips_into<'py>(
    py: Python<'py>,
    path: PathBuf,
    key: Option<&str>,
    out: &Bound<'py, PyAny>,
    selector: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyDict>> {
    let sel = self::selector(selector, key);
    read_out::<Philips>(py, &path, &sel, out)
}

/// `(array, attrs)` of a `.par`/`.rec` pair: `[x, y, slice, volume]` in `float_dtype` (`"float64"`, the
/// default, or `"float32"`), scaled to the console's values (`scaling="dv"`) or to floating-point
/// values comparable between images (`"fp"`). `rescale=False` returns the stored pixels.
/// A header that announces other numbers of slices, echoes or dynamics than it lists needs `permit_truncated=True`.
#[pyfunction]
#[pyo3(signature = (path, selector=None, rescale=true, float_dtype=None, scaling="dv", permit_truncated=false))]
fn read_parrec<'py>(
    py: Python<'py>,
    path: PathBuf,
    selector: Option<&Bound<'py, PyAny>>,
    rescale: bool,
    float_dtype: Option<&str>,
    scaling: &str,
    permit_truncated: bool,
) -> PyResult<Record<'py>> {
    let sel = self::selector(selector, None);
    let image = py.detach(|| {
        let values = Values::parse(rescale, float_dtype)?;
        let scaling = Scaling::parse(scaling)?;
        ParRec::open_with(&path, &sel, values, scaling, permit_truncated)
    });
    record(py, image.map_err(|e| to_py("parrec", e))?)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(read_philips, m)?)?;
    m.add_function(wrap_pyfunction!(read_philips_into, m)?)?;
    m.add_function(wrap_pyfunction!(read_parrec, m)?)
}
