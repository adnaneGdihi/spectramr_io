//! Python bindings of the repetition mask pair (`masks/rep.rs`): the 1-D line pair, the 2-D grid
//! and calibration window, the trajectory-built `M1` and the second mask. Masks are C-contiguous
//! `uint8`; the owner's permutations and angle offset are arguments.

use super::super::c_slice;
use super::super::plane::{err, no_overlap};
use super::request::ordering_spec;
use super::traj::put;
use crate::masks::rep::{self, Mode};
use numpy::{
    PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1, PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `draw_rep_masks` (1-D) into `m1_out`, `m2_out` `(W,)`; `perm1`/`perm2` are the owner's
/// `randperm`s of the candidate lines (`perm2` unused by `same` and `full_target`).
#[pyfunction]
#[pyo3(signature = (support, center_fraction, acceleration, mode, perm1, m1_out, m2_out, perm2=None))]
#[allow(clippy::too_many_arguments)]
fn rep_pair_1d_into(
    py: Python<'_>,
    support: PyReadonlyArray1<'_, u8>,
    center_fraction: f64,
    acceleration: f64,
    mode: &str,
    perm1: PyReadonlyArray1<'_, i64>,
    mut m1_out: PyReadwriteArray1<'_, u8>,
    mut m2_out: PyReadwriteArray1<'_, u8>,
    perm2: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<()> {
    no_overlap(py, support.as_any(), m1_out.as_any())?;
    no_overlap(py, support.as_any(), m2_out.as_any())?;
    let mode = Mode::parse(mode).map_err(err)?;
    let (s, p1) = (c_slice("support", &support)?, c_slice("perm1", &perm1)?);
    let p2 = perm2
        .as_ref()
        .map(|p| c_slice("perm2", p))
        .transpose()?
        .unwrap_or(&[]);
    let (m1, m2) = py
        .detach(|| rep::pair_1d(s, center_fraction, acceleration, mode, p1, p2))
        .map_err(err)?;
    put(&mut m1_out, &m1, "m1_out")?;
    put(&mut m2_out, &m2, "m2_out")
}

/// `draw_rep_masks_2d`'s grid and calibration window into `(H, W)` outputs; returns the count.
#[pyfunction]
fn rep_grid_2d_into(
    py: Python<'_>,
    support: PyReadonlyArray1<'_, u8>,
    center_fraction: f64,
    acceleration: f64,
    mut grid_out: PyReadwriteArray2<'_, u8>,
    mut calib_out: PyReadwriteArray2<'_, u8>,
) -> PyResult<usize> {
    no_overlap(py, support.as_any(), grid_out.as_any())?;
    no_overlap(py, support.as_any(), calib_out.as_any())?;
    no_overlap(py, grid_out.as_any(), calib_out.as_any())?;
    let h = grid_out.shape()[0];
    let s = c_slice("support", &support)?.to_vec();
    let (g, c) = py.detach(|| rep::grid_2d(&s, h, center_fraction));
    put(&mut grid_out, &g, "grid_out")?;
    put(&mut calib_out, &c, "calib_out")?;
    rep::count_2d(&g, &c, acceleration).map_err(err)
}

/// `_trajectory_drawer`'s `M1` for the drawn `angle_offset` into `out` `(H, W)`.
#[pyfunction]
#[pyo3(signature = (kind, grid, calib, count, out, params=None))]
fn rep_trajectory_m1_into(
    py: Python<'_>,
    kind: &str,
    grid: PyReadonlyArray2<'_, u8>,
    calib: PyReadonlyArray2<'_, u8>,
    count: usize,
    mut out: PyReadwriteArray2<'_, u8>,
    params: Option<Bound<'_, PyDict>>,
) -> PyResult<()> {
    no_overlap(py, grid.as_any(), out.as_any())?;
    no_overlap(py, calib.as_any(), out.as_any())?;
    let h = grid.shape()[0];
    let (spec, offset) = ordering_spec(kind, h, grid.shape()[1], params.as_ref())?;
    let (g, c) = (c_slice("grid", &grid)?, c_slice("calib", &calib)?);
    let m = py
        .detach(|| {
            let ordering = spec.build()?;
            rep::trajectory_m1_at(&ordering, offset, g, c, h, count)
        })
        .map_err(err)?;
    put(&mut out, &m, "out")
}

/// `M2 | ~grid` of the 2-D pair into `out`; `m1_again` for `independent`, `perm` (the
/// `randperm` of the supported bins `M1` lacks) for `complementary` above R = 2.
#[pyfunction]
#[pyo3(signature = (mode, grid, calib, m1, acceleration, out, m1_again=None, perm=None))]
#[allow(clippy::too_many_arguments)]
fn rep_m2_2d_into(
    py: Python<'_>,
    mode: &str,
    grid: PyReadonlyArray2<'_, u8>,
    calib: PyReadonlyArray2<'_, u8>,
    m1: PyReadonlyArray2<'_, u8>,
    acceleration: f64,
    mut out: PyReadwriteArray2<'_, u8>,
    m1_again: Option<PyReadonlyArray2<'_, u8>>,
    perm: Option<PyReadonlyArray1<'_, i64>>,
) -> PyResult<()> {
    no_overlap(py, m1.as_any(), out.as_any())?;
    let mode = Mode::parse(mode).map_err(err)?;
    let (g, c, a) = (
        c_slice("grid", &grid)?,
        c_slice("calib", &calib)?,
        c_slice("m1", &m1)?,
    );
    let again = m1_again
        .as_ref()
        .map(|x| c_slice("m1_again", x))
        .transpose()?;
    let p = perm
        .as_ref()
        .map(|x| c_slice("perm", x))
        .transpose()?
        .unwrap_or(&[]);
    let m = py
        .detach(|| rep::m2_2d(mode, g, c, a, acceleration, again, p))
        .map_err(err)?;
    put(&mut out, &m, "out")
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rep_pair_1d_into, m)?)?;
    m.add_function(wrap_pyfunction!(rep_grid_2d_into, m)?)?;
    m.add_function(wrap_pyfunction!(rep_trajectory_m1_into, m)?)?;
    m.add_function(wrap_pyfunction!(rep_m2_2d_into, m)?)?;
    Ok(())
}
