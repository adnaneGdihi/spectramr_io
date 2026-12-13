//! Python bindings of the NUFFT trajectories and analytic density compensations the owners
//! build in `trajectories.py`: `TrajectoryFactory.get_radial_trajectory`, `get_spiral_trajectory`,
//! `get_epi_trajectory`, the dispatch of `trajectory_dispatch.get_trajectory`, and
//! `gridding.RadialDCF` (`masks::traj`, nothing new on the Rust side). Float32 `(2, N)`
//! coordinates in `[-pi, pi]` (row 0 `kx`) and `(N,)` weights, in the owner's operation order.
//!
//! Pinned differences: libm `cosf`/`sinf` for torch's SLEEF (a coordinate can differ by an ulp);
//! the spiral takes the owner's defaults only (`variable_density=True`, `max_grad`, `max_slew`,
//! `dt`), any of those keys is refused; `radial` with no spokes, or an `epi` acceleration above
//! the height (no lines), is refused where the owner returns an empty trajectory or fails late.

use super::super::c_slice;
use super::super::plane::{Params, err};
use crate::masks::traj::{self as mk, Trajectory};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// More samples than this is refused rather than allocated.
const MAX_SAMPLES: usize = 1 << 31;

/// One trajectory request, parsed and checked.
pub enum Spec {
    Radial {
        per: usize,
        spokes: usize,
        golden: bool,
    },
    Spiral {
        arms: usize,
        turns: f64,
        per: usize,
        golden: bool,
    },
    Epi {
        h: usize,
        w: usize,
        accel: usize,
    },
}

fn bad(msg: String) -> PyErr {
    PyValueError::new_err(msg)
}

impl Spec {
    /// `get_trajectory(kind, (h, w), **params)`'s request; an unknown kind or key raises.
    pub fn parse(
        kind: &str,
        h: usize,
        w: usize,
        params: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Spec> {
        let mut p = Params::new(params);
        let side = h.max(w);
        let spec = match kind {
            "radial" | "golden_angle" => {
                let spokes = p.opt::<usize>("num_spokes")?.unwrap_or(128);
                let per = p.opt::<usize>("samples_per_spoke")?.unwrap_or(side);
                let golden = if kind == "radial" {
                    p.opt::<bool>("golden_angle")?.unwrap_or(false)
                } else {
                    true
                };
                if spokes < 1 || per < 1 {
                    return Err(bad(format!(
                        "num_spokes and samples_per_spoke must be >= 1, got {spokes}, {per}"
                    )));
                }
                Spec::Radial {
                    per,
                    spokes,
                    golden,
                }
            }
            "spiral" => {
                let arms = p.opt::<usize>("num_arms")?.unwrap_or(16);
                let turns = p.opt::<f64>("num_turns")?.unwrap_or(4.0);
                let per = p.opt::<usize>("samples_per_arm")?.unwrap_or(2 * side);
                let golden = p.opt::<bool>("golden_angle")?.unwrap_or(false);
                if arms < 1 || per < 2 || !turns.is_finite() {
                    return Err(bad(format!(
                        "spiral needs num_arms >= 1, samples_per_arm >= 2 and finite \
                         num_turns, got {arms}, {per}, {turns}"
                    )));
                }
                Spec::Spiral {
                    arms,
                    turns,
                    per,
                    golden,
                }
            }
            "epi" => {
                let accel = p.opt::<usize>("acceleration")?.unwrap_or(1);
                if accel < 1 || h / accel == 0 {
                    return Err(bad(format!(
                        "acceleration must be in 1..={h} (lines = floor(H / acceleration)), got {accel}"
                    )));
                }
                Spec::Epi { h, w, accel }
            }
            _ => return Err(bad(format!("Unknown trajectory type: {kind}"))),
        };
        p.done()?;
        let n = spec.len()?;
        if n == 0 || n > MAX_SAMPLES {
            return Err(bad(format!(
                "{kind} trajectory of {n} samples is outside 1..={MAX_SAMPLES}"
            )));
        }
        Ok(spec)
    }

    /// The samples `N` of the trajectory.
    pub fn len(&self) -> PyResult<usize> {
        let (a, b) = match *self {
            Spec::Radial { per, spokes, .. } => (per, spokes),
            Spec::Spiral { arms, per, .. } => (per, arms),
            Spec::Epi { h, w, accel } => (w, h / accel),
        };
        a.checked_mul(b)
            .ok_or_else(|| bad("trajectory size overflows".into()))
    }

    /// The `(trajectory, dcf)` pair, the dcf the owner's own (ones for EPI).
    pub fn build(&self) -> PyResult<(Trajectory, Vec<f32>)> {
        Ok(match *self {
            Spec::Radial {
                per,
                spokes,
                golden,
            } => (
                mk::radial(per, spokes, golden),
                mk::radial_dcf(per, spokes).map_err(err)?,
            ),
            Spec::Spiral {
                arms,
                turns,
                per,
                golden,
            } => (
                mk::spiral(arms, turns, per, golden),
                mk::spiral_dcf(arms, per),
            ),
            Spec::Epi { h, w, accel } => {
                let t = mk::epi(h, w, accel);
                let n = t.kx.len();
                (t, vec![1.0; n])
            }
        })
    }
}

type Made<'py> = (Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<f32>>);

fn pair<'py>(py: Python<'py>, (t, dcf): (Trajectory, Vec<f32>)) -> Made<'py> {
    let n = t.kx.len();
    let mut flat = t.kx;
    flat.extend(t.ky);
    let traj = PyArray1::from_vec(py, flat)
        .reshape([2, n])
        .expect("2n values reshape to (2, n)");
    (traj, PyArray1::from_vec(py, dcf))
}

/// `get_trajectory(kind, (height, width), **params)` as `(traj (2, N), dcf (N,))`; `kind` is
/// `radial`, `golden_angle`, `spiral` or `epi`.
#[pyfunction]
#[pyo3(signature = (kind, height, width, params=None))]
fn nufft_trajectory<'py>(
    py: Python<'py>,
    kind: &str,
    height: usize,
    width: usize,
    params: Option<Bound<'py, PyDict>>,
) -> PyResult<Made<'py>> {
    let spec = Spec::parse(kind, height, width, params.as_ref())?;
    Ok(pair(py, py.detach(|| spec.build())?))
}

/// The samples `N` of [`nufft_trajectory`]'s result, for a caller that allocates the outputs.
#[pyfunction]
#[pyo3(signature = (kind, height, width, params=None))]
fn nufft_trajectory_len(
    kind: &str,
    height: usize,
    width: usize,
    params: Option<Bound<'_, PyDict>>,
) -> PyResult<usize> {
    Spec::parse(kind, height, width, params.as_ref())?.len()
}

/// `RadialDCF(num_spokes, samples_per_spoke)` on a `(2, N)` float32 trajectory.
#[pyfunction]
fn nufft_ramp_dcf<'py>(
    py: Python<'py>,
    traj: PyReadonlyArray2<'py, f32>,
    num_spokes: usize,
    samples_per_spoke: usize,
) -> PyResult<Bound<'py, PyArray1<f32>>> {
    if num_spokes < 1 || samples_per_spoke < 2 {
        return Err(bad(format!(
            "num_spokes must be >= 1 and samples_per_spoke >= 2, got {num_spokes}, {samples_per_spoke}"
        )));
    }
    if traj.shape()[0] != 2 {
        return Err(bad(format!("traj must be (2, N), got {:?}", traj.shape())));
    }
    let n = traj.shape()[1];
    let k = c_slice("traj", &traj)?;
    let t = Trajectory {
        kx: k[..n].to_vec(),
        ky: k[n..].to_vec(),
    };
    Ok(PyArray1::from_vec(
        py,
        py.detach(|| mk::ramp_dcf(&t, num_spokes)),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(nufft_trajectory, m)?)?;
    m.add_function(wrap_pyfunction!(nufft_trajectory_len, m)?)?;
    m.add_function(wrap_pyfunction!(nufft_ramp_dcf, m)?)
}
