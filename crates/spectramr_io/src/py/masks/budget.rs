//! Python bindings of `masks/budget.rs`, the acquired-line budget of `acquired_line_budget.py`.
//! Masks are C-contiguous `uint8` (1 sampled); `dynamic_lines_into` takes the owner's per-seed
//! `randperm` as `shuffle` (bitwise parity). The `spectramr_io.masks` module is the
//! tensor API; it sends a CUDA tensor to the device entries of `backend/cuda/masks/budget.rs`.

use super::super::plane::err;
use super::super::{c_slice, c_slice_mut};
use crate::masks::budget::{self, Ranking};
use numpy::{
    IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadwriteArray2,
    PyUntypedArrayMethods,
};
use pyo3::prelude::*;

type Ranked<'py> = (
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<i64>>,
    Bound<'py, PyArray1<u8>>,
);

fn ranked(py: Python<'_>, r: Ranking) -> Ranked<'_> {
    (
        r.order.into_pyarray(py),
        r.kept.into_pyarray(py),
        r.core.into_pyarray(py),
    )
}

/// `rank_lines` of a `(T, N)` cascade: `(order, kept, core)`.
#[pyfunction]
fn budget_rank_lines<'py>(
    py: Python<'py>,
    cascade: PyReadonlyArray2<'py, u8>,
    strict: bool,
) -> PyResult<Ranked<'py>> {
    let (t, n) = (cascade.shape()[0], cascade.shape()[1]);
    let src = c_slice("cascade", &cascade)?;
    let r = py
        .detach(|| budget::rank_lines(src, t, n, strict))
        .map_err(err)?;
    Ok(ranked(py, r))
}

/// `rank_bins` of a `(T, H, W)` cascade; `core` is the `H * W` guaranteed core or `None`.
#[pyfunction]
#[pyo3(signature = (cascade, strict, core=None))]
fn budget_rank_bins<'py>(
    py: Python<'py>,
    cascade: PyReadonlyArray3<'py, u8>,
    strict: bool,
    core: Option<PyReadonlyArray1<'py, u8>>,
) -> PyResult<Ranked<'py>> {
    let s = cascade.shape();
    let (t, hw) = (s[0], (s[1], s[2]));
    let src = c_slice("cascade", &cascade)?;
    let core = core.as_ref().map(|c| c_slice("core", c)).transpose()?;
    let r = py
        .detach(|| budget::rank_bins(src, t, hw, core, strict))
        .map_err(err)?;
    Ok(ranked(py, r))
}

/// `acquired_budget`: `(B, T)` counts, flattened row-major.
#[pyfunction]
fn budget_counts<'py>(
    py: Python<'py>,
    kept: PyReadonlyArray1<'py, i64>,
    n_acquired: PyReadonlyArray1<'py, i64>,
    n: usize,
    strict: bool,
) -> PyResult<Bound<'py, PyArray1<i64>>> {
    let (k, a) = (c_slice("kept", &kept)?, c_slice("n_acquired", &n_acquired)?);
    let out = py
        .detach(|| budget::acquired_budget(k, a, n, strict))
        .map_err(err)?;
    Ok(out.into_pyarray(py))
}

/// `budget_lines` into `out` `(B, N)`: the ranking is `(order, kept, strict)`.
#[pyfunction]
fn budget_lines_into(
    py: Python<'_>,
    order: PyReadonlyArray1<'_, i64>,
    kept: PyReadonlyArray1<'_, i64>,
    strict: bool,
    timesteps: PyReadonlyArray1<'_, i64>,
    acquired: PyReadonlyArray2<'_, u8>,
    mut out: PyReadwriteArray2<'_, u8>,
) -> PyResult<()> {
    let r = Ranking {
        order: c_slice("order", &order)?.to_vec(),
        kept: c_slice("kept", &kept)?.to_vec(),
        core: Vec::new(),
        strict,
    };
    let (steps, acq) = (
        c_slice("timesteps", &timesteps)?,
        c_slice("acquired", &acquired)?,
    );
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| budget::budget_lines(&r, steps, acq, dst))
        .map_err(err)
}

/// `dynamic_lines` into `out` `(B, N)`; `draws`, `acquired`, `shuffle` are `(B, N)`.
#[pyfunction]
fn dynamic_lines_into(
    py: Python<'_>,
    draws: PyReadonlyArray2<'_, u8>,
    acquired: PyReadonlyArray2<'_, u8>,
    core: PyReadonlyArray1<'_, u8>,
    shuffle: PyReadonlyArray2<'_, i64>,
    budget: PyReadonlyArray1<'_, i64>,
    mut out: PyReadwriteArray2<'_, u8>,
) -> PyResult<()> {
    let (d, a) = (c_slice("draws", &draws)?, c_slice("acquired", &acquired)?);
    let (c, s) = (c_slice("core", &core)?, c_slice("shuffle", &shuffle)?);
    let b = c_slice("budget", &budget)?;
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| budget::dynamic_lines(d, a, c, s, b, dst))
        .map_err(err)
}

/// `core_budget_defect`: the owner's message, or `None`.
#[pyfunction]
fn budget_core_defect(
    n_core: i64,
    kept: PyReadonlyArray1<'_, i64>,
    num_lines: usize,
    min_acquired: i64,
    strict: bool,
) -> PyResult<Option<String>> {
    let k = c_slice("kept", &kept)?;
    budget::core_budget_defect(n_core, k, num_lines, min_acquired, strict).map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(budget_rank_lines, m)?)?;
    m.add_function(wrap_pyfunction!(budget_rank_bins, m)?)?;
    m.add_function(wrap_pyfunction!(budget_counts, m)?)?;
    m.add_function(wrap_pyfunction!(budget_lines_into, m)?)?;
    m.add_function(wrap_pyfunction!(dynamic_lines_into, m)?)?;
    m.add_function(wrap_pyfunction!(budget_core_defect, m)?)?;
    Ok(())
}
