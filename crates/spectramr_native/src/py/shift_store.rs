//! Python surface of the NEX shift store (`core/shift_store.rs`), the one owner of
//! `nex_shifts.json` behind `data/datasets/m4raw_nex_shift_store.py`. The header is this crate's
//! estimator settings (`kernels::repetition::register`), so a store records what the estimate it
//! replaces would have used. The GIL is released while a writer waits for the lock.

use super::core::shift_store::{self, Groups, Header};
use super::kernels::repetition::register::{SLICES, UPSAMPLE};
use super::plane::err;
use numpy::{PyArrayDescrMethods, PyReadonlyArray2, PyUntypedArray, PyUntypedArrayMethods, dtype};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use std::path::PathBuf;

/// `(key, [(dy, dx), ...])` per group, as Python receives them.
type Listed = Vec<(String, Vec<(f64, f64)>)>;

const HEADER: Header = Header {
    slices: SLICES as i64,
    upsample: UPSAMPLE as i64,
};

/// One group's shifts from a float64 `(n, 2)` ndarray; any other dtype or shape is refused,
/// never cast.
fn shifts_of(key: &str, a: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64)>> {
    let u = a.cast::<PyUntypedArray>().map_err(|_| {
        PyTypeError::new_err(format!(
            "shifts of {key:?} must be a numpy array, got {}",
            a.get_type()
        ))
    })?;
    if !u.dtype().is_equiv_to(&dtype::<f64>(a.py())) {
        return Err(PyTypeError::new_err(format!(
            "shifts of {key:?} must be float64, got {}",
            u.dtype()
        )));
    }
    if u.ndim() != 2 || u.shape()[1] != 2 {
        return Err(PyValueError::new_err(format!(
            "shifts of {key:?} must be (n, 2) (dy, dx), got shape {:?}",
            u.shape()
        )));
    }
    let r: PyReadonlyArray2<'_, f64> = a.extract()?;
    let v = r.as_array();
    Ok(v.rows().into_iter().map(|row| (row[0], row[1])).collect())
}

/// Merges `groups` (`(key, float64 (n, 2))` pairs) into the store under `root`; the store's path.
#[pyfunction]
fn write_shift_groups(
    py: Python<'_>,
    root: PathBuf,
    groups: Vec<(String, Bound<'_, PyAny>)>,
) -> PyResult<PathBuf> {
    let mut all = Groups::new();
    for (k, a) in &groups {
        if all.insert(k.clone(), shifts_of(k, a)?).is_some() {
            return Err(PyValueError::new_err(format!("group {k:?} is given twice")));
        }
    }
    py.detach(|| shift_store::write(&root, HEADER, all))
        .map_err(err)
}

/// Every group under `root` as `(key, [(dy, dx), ...])`, sorted by key; empty when none.
#[pyfunction]
fn read_shift_groups(py: Python<'_>, root: PathBuf) -> PyResult<Listed> {
    let g = py
        .detach(|| shift_store::read(&root, HEADER))
        .map_err(err)?;
    Ok(g.into_iter().collect())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(write_shift_groups, m)?)?;
    m.add_function(wrap_pyfunction!(read_shift_groups, m)?)
}
