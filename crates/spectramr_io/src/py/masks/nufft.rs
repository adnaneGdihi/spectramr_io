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
use super::super::plane::err;
use super::request::nufft_spec;
use crate::masks::traj::{self as mk, Trajectory};
use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn bad(msg: String) -> PyErr {
    PyValueError::new_err(msg)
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
    let spec = nufft_spec(kind, height, width, params.as_ref())?;
    let dcf = py.detach(|| spec.build().and_then(|(t, _)| spec.dcf().map(|d| (t, d))));
    Ok(pair(py, dcf.map_err(err)?))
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
    nufft_spec(kind, height, width, params.as_ref())?
        .samples()
        .map_err(err)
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
