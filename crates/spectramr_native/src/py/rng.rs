//! Python bindings of `rng/`: the seed derivation and two bulk fills, for parity tests.
//! Items follow `seeding._encode`: int (any size, through `str(int)`) or str; bool is refused.

use super::super::rng::{Item, Stream, derive_seed as derive};
use numpy::{PyArrayDescrMethods, PyReadwriteArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyInt, PyString};

enum Owned {
    Dec(String),
    Str(String),
}

impl Owned {
    fn item(&self) -> Item<'_> {
        match self {
            Owned::Dec(t) => Item::Dec(t),
            Owned::Str(s) => Item::Str(s),
        }
    }
}

fn owned(v: &Bound<'_, PyAny>) -> PyResult<Owned> {
    if v.is_instance_of::<PyBool>()
        || !(v.is_instance_of::<PyInt>() || v.is_instance_of::<PyString>())
    {
        let ty = v.get_type().name()?;
        return Err(PyTypeError::new_err(format!(
            "seed scope items must be int or str, got {ty}: {}",
            v.repr()?
        )));
    }
    if v.is_instance_of::<PyInt>() {
        Ok(Owned::Dec(v.str()?.to_string()))
    } else {
        Ok(Owned::Str(v.extract::<String>()?))
    }
}

fn stream_of(root: &Bound<'_, PyAny>, name: &str, scope: &[Bound<'_, PyAny>]) -> PyResult<Stream> {
    let r = owned(root)?;
    let items = scope.iter().map(owned).collect::<PyResult<Vec<Owned>>>()?;
    let scope: Vec<Item<'_>> = items.iter().map(Owned::item).collect();
    let seed = derive(r.item(), name, &scope).map_err(PyValueError::new_err)?;
    Ok(Stream::from_seed(seed))
}

/// The 63-bit seed `spectramr.core.seeding._hash(root, name, scope_items)` returns.
#[pyfunction]
#[pyo3(signature = (root, name, scope_items=Vec::new()))]
fn derive_seed(
    root: &Bound<'_, PyAny>,
    name: &str,
    scope_items: Vec<Bound<'_, PyAny>>,
) -> PyResult<u64> {
    Ok(stream_of(root, name, &scope_items)?.seed())
}

/// Which fill a call asks for.
#[derive(Clone, Copy)]
enum Kind {
    Uniform,
    Normal,
}

fn fill(
    py: Python<'_>,
    st: Stream,
    out: &Bound<'_, PyAny>,
    start: u64,
    kind: Kind,
) -> PyResult<()> {
    let arr = out.cast::<PyUntypedArray>()?;
    let wrong = || PyTypeError::new_err("out must be a C-contiguous float32 or float64 array");
    if arr.dtype().is_equiv_to(&numpy::dtype::<f32>(py)) {
        let mut w: PyReadwriteArrayDyn<'_, f32> = out.extract()?;
        let s = super::c_slice_mut("out", &mut w)?;
        py.detach(|| match kind {
            Kind::Uniform => st.fill_uniform_f32(start, s),
            Kind::Normal => st.fill_normal_f32(start, s),
        })
        .map_err(PyValueError::new_err)
    } else if arr.dtype().is_equiv_to(&numpy::dtype::<f64>(py)) {
        let mut w: PyReadwriteArrayDyn<'_, f64> = out.extract()?;
        let s = super::c_slice_mut("out", &mut w)?;
        py.detach(|| match kind {
            Kind::Uniform => st.fill_uniform_f64(start, s),
            Kind::Normal => st.fill_normal_f64(start, s),
        })
        .map_err(PyValueError::new_err)
    } else {
        Err(wrong())
    }
}

/// Uniform `[0, 1)` draws `start ..` of stream (root, name, scope) into `out` (float32/float64).
#[pyfunction]
#[pyo3(signature = (root, name, scope_items, out, start=0))]
fn stream_fill_uniform(
    py: Python<'_>,
    root: &Bound<'_, PyAny>,
    name: &str,
    scope_items: Vec<Bound<'_, PyAny>>,
    out: &Bound<'_, PyAny>,
    start: u64,
) -> PyResult<()> {
    fill(
        py,
        stream_of(root, name, &scope_items)?,
        out,
        start,
        Kind::Uniform,
    )
}

/// Standard-normal draws `start ..` of stream (root, name, scope) into `out` (float32/float64).
#[pyfunction]
#[pyo3(signature = (root, name, scope_items, out, start=0))]
fn stream_fill_normal(
    py: Python<'_>,
    root: &Bound<'_, PyAny>,
    name: &str,
    scope_items: Vec<Bound<'_, PyAny>>,
    out: &Bound<'_, PyAny>,
    start: u64,
) -> PyResult<()> {
    fill(
        py,
        stream_of(root, name, &scope_items)?,
        out,
        start,
        Kind::Normal,
    )
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(derive_seed, m)?)?;
    m.add_function(wrap_pyfunction!(stream_fill_uniform, m)?)?;
    m.add_function(wrap_pyfunction!(stream_fill_normal, m)?)
}
