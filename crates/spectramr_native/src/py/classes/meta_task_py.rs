//! The Python surface of the task wrapper (`datasets::meta_task`): the options check, one task's
//! draw, and the constants the mask stage applies, for the run's provenance stamp.
//! Peak memory: the task's indices.

use super::super::super::datasets::meta_task::{MetaTask, OPTIONS, TASK_PARAMS};
use super::super::super::rng::Stream;
use super::super::super::transforms::project::meta_task as stage;
use super::super::plane::{err, refuse_unknown};
use super::stage_args_project_check::get;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt};

type Checked = (usize, usize, usize, Vec<f64>);

fn int(name: &str, v: &Bound<'_, PyAny>) -> PyResult<i64> {
    if v.is_instance_of::<PyInt>() && !v.is_instance_of::<PyBool>() {
        return v.extract();
    }
    Err(PyTypeError::new_err(format!(
        "MetaTask option {name} must be an int, got {}",
        v.repr()?
    )))
}

/// `options` (all of `OPTIONS` given, no other name) as (support, query, tasks per epoch, factors);
/// an unknown option raises by name, as does a bool, a string or a non-finite acceleration.
#[pyfunction]
fn plane_meta_task_check(options: &Bound<'_, PyDict>) -> PyResult<Checked> {
    refuse_unknown(options, &OPTIONS, |k| {
        PyValueError::new_err(format!(
            "MetaTask has no option {k:?}; its options are {OPTIONS:?}"
        ))
    })?;
    let factors = get(options, "acceleration_factors")?
        .try_iter()?
        .map(|f| {
            let f = f?;
            if f.is_instance_of::<PyBool>()
                || !(f.is_instance_of::<PyInt>() || f.is_instance_of::<PyFloat>())
            {
                return Err(PyTypeError::new_err(format!(
                    "MetaTask option acceleration_factors takes numbers, got {}",
                    f.repr()?
                )));
            }
            f.extract::<f64>()
        })
        .collect::<PyResult<Vec<f64>>>()?;
    let mut n = [0i64; 3];
    for (slot, name) in n.iter_mut().zip(&OPTIONS[..3]) {
        *slot = int(name, &get(options, name)?)?;
    }
    let t = MetaTask::new(n[0], n[1], n[2], factors).map_err(err)?;
    Ok((t.support, t.query, t.tasks_per_epoch, t.factors))
}

/// The task parameters (`task_params`) the owner reads, which `plane_meta_task_check` serves.
#[pyfunction]
fn plane_meta_task_params() -> Vec<&'static str> {
    TASK_PARAMS.to_vec()
}

/// One task from the stream keyed by `seed` over a base of `n_base` items: the acceleration (None
/// without factors), the support and the query indices.
#[pyfunction]
fn plane_meta_task_draw(
    seed: u64,
    task: Checked,
    n_base: usize,
) -> PyResult<(Option<f64>, Vec<usize>, Vec<usize>)> {
    let (support, query, tasks, factors) = task;
    let t = MetaTask::new(support as i64, query as i64, tasks as i64, factors).map_err(err)?;
    let d = t
        .draw(&Stream::from_owner_seed(seed), n_base)
        .map_err(err)?;
    Ok((d.acceleration, d.support, d.query))
}

/// What the mask stage applies, as the provenance stamp records it.
#[pyfunction]
fn plane_meta_task_constants(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("mask", "linear")?;
    d.set_item("ladder_steps", stage::LADDER_STEPS)?;
    d.set_item("max_acceleration", stage::MAX_ACCELERATION)?;
    d.set_item("center_fraction", stage::CENTER_FRACTION)?;
    d.set_item("permutation_seed", stage::PERM_SEED)?;
    d.set_item("source_keys", stage::SOURCE_KEYS.to_vec())?;
    d.set_item("outputs", [stage::INPUT_KEY, stage::TARGET_KEY])?;
    d.set_item("mask_axes", "(H, W)")?;
    Ok(d)
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_meta_task_check, m)?)?;
    m.add_function(wrap_pyfunction!(plane_meta_task_params, m)?)?;
    m.add_function(wrap_pyfunction!(plane_meta_task_draw, m)?)?;
    m.add_function(wrap_pyfunction!(plane_meta_task_constants, m)?)
}
