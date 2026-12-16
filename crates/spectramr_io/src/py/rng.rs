//! Python bindings of `rng/`: the seed derivation and two bulk fills, split across scoped threads
//! above 1 MiB (bitwise the same for any thread count).
//! Items follow `seeding._encode`: int (any size, through `str(int)`) or str; bool is refused.

#[cfg(feature = "parity")]
use super::super::core::error::Result;
#[cfg(feature = "parity")]
use super::super::core::scoped_par;
#[cfg(feature = "parity")]
use super::super::rng::Stream;
#[cfg(feature = "parity")]
use super::super::rng::stream::end_of as end_check;
use super::super::rng::{DrawId, Item, derive_seed as derive};
use super::plane::err;
#[cfg(feature = "parity")]
use super::plane::threads_of;
#[cfg(feature = "parity")]
use numpy::{PyArrayDescrMethods, PyReadwriteArrayDyn, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::PyTypeError;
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

#[cfg(feature = "parity")]
fn stream_of(root: &Bound<'_, PyAny>, name: &str, scope: &[Bound<'_, PyAny>]) -> PyResult<Stream> {
    Ok(Stream::from_owner_seed(seed_of(root, name, scope)?))
}

fn seed_of(root: &Bound<'_, PyAny>, name: &str, scope: &[Bound<'_, PyAny>]) -> PyResult<u64> {
    let r = owned(root)?;
    let items = scope.iter().map(owned).collect::<PyResult<Vec<Owned>>>()?;
    let scope: Vec<Item<'_>> = items.iter().map(Owned::item).collect();
    derive(r.item(), name, &scope).map_err(err)
}

/// The 63-bit seed `spectramr.core.seeding._hash(root, name, scope_items)` returns.
#[pyfunction]
#[pyo3(signature = (root, name, scope_items=Vec::new()))]
fn derive_seed(
    root: &Bound<'_, PyAny>,
    name: &str,
    scope_items: Vec<Bound<'_, PyAny>>,
) -> PyResult<u64> {
    seed_of(root, name, &scope_items)
}

/// The seed of draw `k` of `op` on `sample` in pass `pass` under `root` (`DrawId::PerDraw`).
#[pyfunction]
fn plane_draw_seed(
    root: &Bound<'_, PyAny>,
    pass: i64,
    sample: &str,
    op: &str,
    k: &str,
) -> PyResult<u64> {
    let r = owned(root)?;
    let id = DrawId::PerDraw {
        pass,
        sample,
        op,
        k,
    };
    id.seed(r.item()).map_err(err)
}

/// The root a loader of `role` gives its samples' scopes (`DrawId::Role`).
#[pyfunction]
fn plane_role_seed(root: &Bound<'_, PyAny>, role: &str) -> PyResult<u64> {
    let r = owned(root)?;
    DrawId::Role { role }.seed(r.item()).map_err(err)
}

/// Which fill a call asks for.
#[cfg(feature = "parity")]
#[derive(Clone, Copy)]
enum Kind {
    Uniform,
    Normal,
}

/// Draws per piece: a draw is a pure function of its index, so any cut gives the same bytes.
#[cfg(feature = "parity")]
const UNIT: usize = 1 << 14;

#[cfg(feature = "parity")]
fn threads_for<T>(s: &[T]) -> PyResult<usize> {
    if std::mem::size_of_val(s) < scoped_par::PAR_MIN_BYTES {
        Ok(1)
    } else {
        threads_of(None)
    }
}

#[cfg(feature = "parity")]
fn par<T: Send>(
    s: &mut [T],
    start: u64,
    threads: usize,
    f: impl Fn(u64, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    end_check(start, s.len())?;
    scoped_par::try_for_each_run(s, UNIT, threads, |first, run| {
        f(start + (first * UNIT) as u64, run)
    })
}

#[cfg(feature = "parity")]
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
        let t = threads_for(s)?;
        py.detach(|| {
            par(s, start, t, |at, run| match kind {
                Kind::Uniform => st.fill_uniform_f32(at, run),
                Kind::Normal => st.fill_normal_f32(at, run),
            })
        })
        .map_err(err)
    } else if arr.dtype().is_equiv_to(&numpy::dtype::<f64>(py)) {
        let mut w: PyReadwriteArrayDyn<'_, f64> = out.extract()?;
        let s = super::c_slice_mut("out", &mut w)?;
        let t = threads_for(s)?;
        py.detach(|| {
            par(s, start, t, |at, run| match kind {
                Kind::Uniform => st.fill_uniform_f64(at, run),
                Kind::Normal => st.fill_normal_f64(at, run),
            })
        })
        .map_err(err)
    } else {
        Err(wrong())
    }
}

/// Uniform `[0, 1)` draws `start ..` of stream (root, name, scope) into `out` (float32/float64).
#[pyfunction]
#[pyo3(signature = (root, name, scope_items, out, start=0))]
#[cfg(feature = "parity")]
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
#[cfg(feature = "parity")]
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
    m.add_function(wrap_pyfunction!(plane_draw_seed, m)?)?;
    m.add_function(wrap_pyfunction!(plane_role_seed, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(stream_fill_uniform, m)?)?;
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(stream_fill_normal, m)?)?;
    Ok(())
}
