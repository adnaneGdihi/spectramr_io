//! Python bindings of the trajectory, SLE and repetition-pair masks (`masks/traj.rs`, `sle.rs`,
//! `rep.rs`). Masks are C-contiguous `uint8`; the owner's draws (angle offset, SLE increments
//! and flips, permutations) are arguments, so every result is bitwise reproducible from them.

use super::super::masks::rank::Ladder;
use super::super::masks::{sle, traj};
use super::plane::Params;
use super::plane::{err, no_overlap};
use super::{c_slice, c_slice_mut};
use numpy::{
    PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3,
    PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

type Bins<'py> = (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, usize);

pub type Ordering =
    Box<dyn FnOnce() -> super::super::core::error::Result<(traj::Trajectory, usize)> + Send>;

/// `kind`'s ordering, parsed under the GIL and built by the returned closure without it.
pub fn ordering(
    kind: &str,
    h: usize,
    w: usize,
    params: Option<&Bound<'_, PyDict>>,
) -> PyResult<Ordering> {
    let mut p = Params::new(params);
    let golden = p.opt("golden_angle")?.unwrap_or(true);
    let build: Ordering = match kind {
        "radial" => {
            let spokes = p.f("num_spokes")? as usize;
            let per = p.opt::<usize>("samples_per_spoke")?.unwrap_or(h.max(w));
            Box::new(move || Ok((traj::radial(per, spokes, golden), per)))
        }
        "spiral" => {
            let (arms, turns, per_arm) = (
                p.f("num_arms")? as usize,
                p.f("num_turns")?,
                p.f("samples_per_arm")? as usize,
            );
            Box::new(move || Ok((traj::spiral(arms, turns, per_arm, golden), 1)))
        }
        "golden_radial" => Box::new(move || Ok(traj::golden_radial_ordering(h, w))),
        "golden_spiral" => {
            let (turns, per_arm) = (p.f("num_turns")?, p.f("samples_per_arm")? as usize);
            Box::new(move || traj::golden_spiral_ordering(h, w, turns, per_arm))
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "unknown trajectory {kind:?}"
            )));
        }
    };
    let offset = p.opt("angle_offset")?.unwrap_or(0.0);
    p.done()?;
    Ok(Box::new(move || {
        build().map(|(t, q)| (traj::rotated(&t, offset), q))
    }))
}

/// `v` into the caller's `dst`, refused unless the sizes agree.
pub fn put<D: numpy::ndarray::Dimension>(
    dst: &mut numpy::PyReadwriteArray<'_, u8, D>,
    v: &[u8],
    name: &str,
) -> PyResult<()> {
    let d = c_slice_mut(name, dst)?;
    if d.len() != v.len() {
        return Err(PyValueError::new_err(format!(
            "{name} holds {}, the mask {}",
            d.len(),
            v.len()
        )));
    }
    d.copy_from_slice(v);
    Ok(())
}

/// The grid bins `(rows, cols, quantum)` of a trajectory: `kind`'s own coordinates, or the
/// owner's float32 `traj` `(2, N)` (kx, ky) when given.
#[pyfunction]
#[pyo3(signature = (kind, height, width, params=None, traj=None))]
fn trajectory_bins<'py>(
    py: Python<'py>,
    kind: &str,
    height: usize,
    width: usize,
    params: Option<Bound<'py, PyDict>>,
    traj: Option<PyReadonlyArray2<'py, f32>>,
) -> PyResult<Bins<'py>> {
    let (t, q) = match &traj {
        Some(a) => {
            let s = c_slice("traj", a)?;
            let n = a.shape()[1];
            (
                traj::Trajectory {
                    kx: s[..n].to_vec(),
                    ky: s[n..].to_vec(),
                },
                1,
            )
        }
        None => {
            let build = ordering(kind, height, width, params.as_ref())?;
            py.detach(build).map_err(err)?
        }
    };
    let (r, c) = py.detach(|| traj::bin_indices(&t, height, width));
    Ok((PyArray1::from_vec(py, r), PyArray1::from_vec(py, c), q))
}

/// `NestedTrajectoryLadder(rows, cols, quantum, core).mask(sample_count(fraction))` into `out`;
/// returns the samples kept.
#[pyfunction]
fn trajectory_mask_into(
    py: Python<'_>,
    rows: PyReadonlyArray1<'_, i64>,
    cols: PyReadonlyArray1<'_, i64>,
    quantum: usize,
    core: PyReadonlyArray2<'_, u8>,
    fraction: f64,
    mut out: PyReadwriteArray2<'_, u8>,
) -> PyResult<usize> {
    no_overlap(py, core.as_any(), out.as_any())?;
    let (h, w) = (out.shape()[0], out.shape()[1]);
    let (r, c, k) = (
        c_slice("rows", &rows)?,
        c_slice("cols", &cols)?,
        c_slice("core", &core)?,
    );
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        let l = Ladder::new(r, c, h, w, quantum, k)?;
        let s = l.sample_count(fraction)?;
        l.mask_into(s, dst).map(|_| s)
    })
    .map_err(err)
}

/// `sample_sle_traces` from the owner's `(T, n_steps)` float32 normal increments.
#[pyfunction]
fn sle_traces<'py>(
    py: Python<'py>,
    kappa: f64,
    increments: PyReadonlyArray2<'py, f32>,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let (t, n) = (increments.shape()[0], increments.shape()[1]);
    let x = c_slice("increments", &increments)?;
    let v = py.detach(|| sle::traces(kappa, n, x)).map_err(err)?;
    PyArray1::from_vec(py, v).reshape([t, n + 1, 2])
}

/// `build_sle_budget_mask` from the owner's shot batches `[(traces (16, P, 2), flips (16, 2))]`;
/// returns the shots used.
#[pyfunction]
#[pyo3(signature = (n_points, batches, max_traces, out, allowed=None))]
fn sle_budget_mask_into(
    py: Python<'_>,
    n_points: usize,
    batches: Vec<(PyReadonlyArray3<'_, f32>, PyReadonlyArray2<'_, u8>)>,
    max_traces: usize,
    mut out: PyReadwriteArray2<'_, u8>,
    allowed: Option<PyReadonlyArray2<'_, u8>>,
) -> PyResult<usize> {
    for (t, f) in &batches {
        no_overlap(py, t.as_any(), out.as_any())?;
        no_overlap(py, f.as_any(), out.as_any())?;
    }
    if let Some(a) = &allowed {
        no_overlap(py, a.as_any(), out.as_any())?;
    }
    let (h, w) = (out.shape()[0], out.shape()[1]);
    let steps = batches.first().map_or(1, |b| b.0.shape()[1]) - 1;
    let owned: Vec<(Vec<f32>, Vec<u8>)> = batches
        .iter()
        .map(|(t, f)| {
            Ok((
                c_slice("traces", t)?.to_vec(),
                c_slice("flips", f)?.to_vec(),
            ))
        })
        .collect::<PyResult<_>>()?;
    let a = allowed
        .as_ref()
        .map(|a| c_slice("allowed", a))
        .transpose()?;
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        let next = |b: usize| {
            owned.get(b).cloned().ok_or_else(|| {
                super::super::core::error::Error::Value(format!("no shot batch {b}"))
            })
        };
        sle::budget_mask(h, w, n_points, a, steps, max_traces, next, dst)
    })
    .map_err(err)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(trajectory_bins, m)?)?;
    m.add_function(wrap_pyfunction!(trajectory_mask_into, m)?)?;
    m.add_function(wrap_pyfunction!(sle_traces, m)?)?;
    m.add_function(wrap_pyfunction!(sle_budget_mask_into, m)?)?;
    super::masks_rep::register(m)
}
