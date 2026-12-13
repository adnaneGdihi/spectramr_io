//! Python bindings of `masks/timestep.rs`: the cold-diffusion masks along a schedule. Masks are
//! C-contiguous `uint8` (1 sampled) written into the caller's array with the GIL released; the
//! `spectramr_io.masks` module puts them on a device. `draws` injects the owner's draws (bitwise
//! parity); without it each item is draw `indices[b]` of `Stream(seed)`. An unknown family,
//! schedule, parameter or an out-of-range timestep raises.

use super::super::plane::{Params, err, threads_of};
use super::super::{c_slice, c_slice_mut};
use super::families::{draws as owner_draws, family};
use crate::masks::family::{Draws, Geometry};
use crate::masks::names::{Kind, Namespace, lookup, unknown};
use crate::masks::schedule::Schedule;
use crate::masks::timestep::Scheduled;
use crate::rng::Stream;
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadwriteArray3, PyUntypedArrayMethods};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};

fn schedule(d: &Bound<'_, PyDict>) -> PyResult<Schedule> {
    let mut p = Params::new(Some(d));
    let kind = p.opt::<String>("acceleration_schedule")?;
    let t = p
        .opt::<usize>("num_timesteps")?
        .ok_or_else(|| PyKeyError::new_err("missing schedule parameter \"num_timesteps\""))?;
    let max = p.f("max_acceleration")?;
    let base = p.opt::<f64>("base_acceleration")?.unwrap_or(1.0);
    let power = p.opt::<f64>("schedule_power")?.unwrap_or(2.0);
    let range = p.opt::<Vec<f64>>("acceleration_range")?;
    let floor = p.opt::<f64>("min_center_fraction")?;
    p.done()?;
    let kind = kind.as_deref().unwrap_or("linear");
    Schedule::new(kind, t, base, max, power, range, floor).map_err(err)
}

/// The family with the scheduled parameters left to the schedule: a caller-given `fraction` or
/// `current_center_fraction` would be a second owner of what the schedule resolves.
/// The owner's recorded draws (`ranking`, `perm`, `budget`, int64) of one item.
fn injected(d: &Bound<'_, PyDict>) -> PyResult<Draws> {
    let mut v = owner_draws(d, &["ranking", "perm", "budget"])?.into_iter();
    let mut next = || v.next().unwrap_or_default();
    Ok(Draws {
        ranking: next(),
        perm: next(),
        budget: next(),
    })
}

pub(super) fn scheduled(
    name: &str,
    params: &Bound<'_, PyDict>,
    sched: &Bound<'_, PyDict>,
) -> PyResult<Scheduled> {
    for k in ["fraction", "current_center_fraction"] {
        if params.contains(k)? {
            return Err(PyValueError::new_err(format!(
                "{k:?} is resolved from the schedule; do not pass it"
            )));
        }
    }
    let Some(Kind::Geometry(geometry)) = lookup(Namespace::Family, name) else {
        return Err(PyValueError::new_err(unknown(Namespace::Family, name)));
    };
    let p = params.copy()?;
    if !matches!(
        geometry,
        Geometry::PartialFourier | Geometry::LearnedPattern
    ) {
        p.set_item("fraction", 1.0)?;
    }
    if geometry == Geometry::VdCartesian1d {
        let c = p
            .get_item("center_fraction")?
            .ok_or_else(|| PyKeyError::new_err("missing parameter \"center_fraction\""))?;
        p.set_item("current_center_fraction", c)?;
    }
    Ok(Scheduled {
        family: family(name, Some(&p))?,
        schedule: schedule(sched)?,
    })
}

/// `out` `(B, H, W)`: item `b` is the family's mask at `timesteps[b]` for draw `indices[b]`.
/// `draws`: one dict for every item or a list with one per item.
#[pyfunction]
#[pyo3(signature = (family_name, params, sched, timesteps, indices, out, seed, draws=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn timestep_masks_into(
    py: Python<'_>,
    family_name: &str,
    params: Bound<'_, PyDict>,
    sched: Bound<'_, PyDict>,
    timesteps: PyReadonlyArray1<'_, i64>,
    indices: PyReadonlyArray1<'_, i64>,
    mut out: PyReadwriteArray3<'_, u8>,
    seed: u64,
    draws: Option<Bound<'_, PyAny>>,
    threads: Option<usize>,
) -> PyResult<()> {
    let s = scheduled(family_name, &params, &sched)?;
    let given = match &draws {
        None => Vec::new(),
        Some(d) => match d.cast::<PyDict>() {
            Ok(one) => vec![injected(one)?],
            Err(_) => d
                .cast::<PyList>()?
                .iter()
                .map(|x| injected(x.cast::<PyDict>()?))
                .collect::<PyResult<_>>()?,
        },
    };
    let idx = c_slice("indices", &indices)?
        .iter()
        .map(|&i| {
            u64::try_from(i).map_err(|_| PyValueError::new_err(format!("negative draw index {i}")))
        })
        .collect::<PyResult<Vec<u64>>>()?;
    let (h, w, n) = (out.shape()[1], out.shape()[2], threads_of(threads)?);
    let steps = c_slice("timesteps", &timesteps)?;
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        s.batch_into(
            (h, w),
            &Stream::from_owner_seed(seed),
            steps,
            &idx,
            &given,
            dst,
            n,
        )
    })
    .map_err(err)
}

/// `out` `(T, H, W)`: the fixed-seed cascade of draw `index` over the schedule's `T` timesteps;
/// `nested_tolerance` turns on the owner's `enforce_nested` (cumulative intersection).
#[pyfunction]
#[pyo3(signature = (family_name, params, sched, out, seed, index=0, nested_tolerance=None, threads=None))]
#[allow(clippy::too_many_arguments)]
fn cascade_into(
    py: Python<'_>,
    family_name: &str,
    params: Bound<'_, PyDict>,
    sched: Bound<'_, PyDict>,
    mut out: PyReadwriteArray3<'_, u8>,
    seed: u64,
    index: u64,
    nested_tolerance: Option<f64>,
    threads: Option<usize>,
) -> PyResult<()> {
    let s = scheduled(family_name, &params, &sched)?;
    if let Some(tol) = nested_tolerance.filter(|t| !(*t > 0.0 && *t <= 1.0)) {
        return Err(PyValueError::new_err(format!(
            "nested_tolerance must lie in (0, 1], got {tol}"
        )));
    }
    let (h, w, n) = (out.shape()[1], out.shape()[2], threads_of(threads)?);
    let dst = c_slice_mut("out", &mut out)?;
    py.detach(|| {
        s.cascade_into(
            (h, w),
            &Stream::from_owner_seed(seed),
            index,
            nested_tolerance,
            dst,
            n,
        )
    })
    .map_err(err)
}

type Factors<'py> = (Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>);

/// `(R(t), sampled fraction)` per timestep: `get_acceleration_factor` and
/// `_target_sampling_fraction`, for provenance and the parity tests.
#[pyfunction]
fn schedule_factors<'py>(
    py: Python<'py>,
    sched: Bound<'py, PyDict>,
    timesteps: PyReadonlyArray1<'py, i64>,
) -> PyResult<Factors<'py>> {
    let s = schedule(&sched)?;
    let steps = c_slice("timesteps", &timesteps)?;
    let r = steps
        .iter()
        .map(|&t| s.factor(t))
        .collect::<Result<Vec<_>, _>>();
    let f = steps
        .iter()
        .map(|&t| s.fraction(t))
        .collect::<Result<Vec<_>, _>>();
    Ok((
        r.map_err(err)?.into_pyarray(py),
        f.map_err(err)?.into_pyarray(py),
    ))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(timestep_masks_into, m)?)?;
    m.add_function(wrap_pyfunction!(cascade_into, m)?)?;
    m.add_function(wrap_pyfunction!(schedule_factors, m)?)?;
    Ok(())
}
