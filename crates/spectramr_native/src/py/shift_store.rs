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
use pyo3::types::{PyFloat, PySequence};
use std::path::PathBuf;

/// `(key, [(dy, dx), ...])` per group, as Python receives them.
type Listed = Vec<(String, Vec<(f64, f64)>)>;

const HEADER: Header = Header {
    slices: SLICES as i64,
    upsample: UPSAMPLE as i64,
};

/// One group's shifts from a float64 `(n, 2)` ndarray or a sequence of `(float, float)` pairs.
/// Any other dtype, element type or shape is refused, never cast: an int is not a float here.
fn shifts_of(key: &str, a: &Bound<'_, PyAny>) -> PyResult<Vec<(f64, f64)>> {
    let shape_err = |got: String| {
        PyValueError::new_err(format!(
            "shifts of {key:?} must be (n, 2) (dy, dx), got {got}"
        ))
    };
    let Ok(u) = a.cast::<PyUntypedArray>() else {
        return pairs_of(key, a, shape_err);
    };
    if !u.dtype().is_equiv_to(&dtype::<f64>(a.py())) {
        return Err(PyTypeError::new_err(format!(
            "shifts of {key:?} must be float64, got {}",
            u.dtype()
        )));
    }
    if u.ndim() != 2 || u.shape()[1] != 2 {
        return Err(shape_err(format!("shape {:?}", u.shape())));
    }
    let r: PyReadonlyArray2<'_, f64> = a.extract()?;
    let v = r.as_array();
    Ok(v.rows().into_iter().map(|row| (row[0], row[1])).collect())
}

/// The sequence form: each row a 2-sequence of Python floats (`np.float64` is one).
fn pairs_of(
    key: &str,
    a: &Bound<'_, PyAny>,
    shape_err: impl Fn(String) -> PyErr,
) -> PyResult<Vec<(f64, f64)>> {
    let not_float = |v: &Bound<'_, PyAny>| {
        PyTypeError::new_err(format!(
            "shifts of {key:?} must be float64 or Python floats, got {}",
            v.get_type()
        ))
    };
    let rows = a.cast::<PySequence>().map_err(|_| not_float(a))?;
    let mut out = Vec::with_capacity(rows.len()?);
    for row in rows.try_iter()? {
        let row = row?;
        let pair = row.cast::<PySequence>().map_err(|_| not_float(&row))?;
        if pair.len()? != 2 {
            return Err(shape_err(format!("a row of {}", pair.len()?)));
        }
        let mut f = [0.0; 2];
        for (i, slot) in f.iter_mut().enumerate() {
            let v = pair.get_item(i)?;
            *slot = v.cast::<PyFloat>().map_err(|_| not_float(&v))?.value();
        }
        out.push((f[0], f[1]));
    }
    Ok(out)
}

/// Merges `groups` (`(key, shifts)` pairs, shifts as [`shifts_of`] takes them) into the store under `root`; the store's path.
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
