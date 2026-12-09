//! The Python entry points of the chain: a stock operation's `apply_transform`
//! (`plane_stage_apply`) and the introspection of which members of a tree run as Python steps.
//! Peak memory: the subject's outputs, as `chain::run`.

use super::super::super::transforms::stage::{Gate, Node};
use super::chain::run_replaying;
use super::replay_py::injected;
use super::stage_args;
use super::stages::{self, Plan};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `apply_transform` of a stock operation: its stage on `subject`, in place, with the inputs
/// Python derived (`overrides`) and the draws it injects (`replay`, `{op: {role: value}}`); no
/// gate and no record of its own.
#[pyfunction]
#[pyo3(signature = (op, subject, overrides=None, replay=None))]
fn plane_stage_apply<'py>(
    op: &Bound<'py, PyAny>,
    subject: &Bound<'py, PyAny>,
    overrides: Option<&Bound<'py, PyDict>>,
    replay: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let replay = injected(replay)?;
    let mut plan = Plan::default();
    let kind: String = op.getattr("_plane_stage")?.extract()?;
    let stage = stage_args::stage(&kind, op, overrides, &mut plan)?.ok_or_else(|| {
        PyTypeError::new_err(format!(
            "{kind}: its Python inputs were not given to the stage"
        ))
    })?;
    let id = stages::templates(op, &mut plan)?;
    let node = Node::Stage {
        gate: Gate { p: 1.0, name: kind },
        stage,
        records: false,
        id,
    };
    run_replaying(&plan, &node, subject, true, replay)
}

/// The class names of the members of `op`'s tree that run as Python steps, in tree order.
#[pyfunction]
#[cfg_attr(not(feature = "parity"), allow(dead_code))]
fn plane_python_steps(op: &Bound<'_, PyAny>) -> PyResult<Vec<String>> {
    let mut plan = Plan::default();
    stages::node(op, &mut plan)?;
    plan.python
        .iter()
        .map(|p| Ok(p.bind(op.py()).get_type().name()?.to_string()))
        .collect()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "parity")]
    m.add_function(wrap_pyfunction!(plane_python_steps, m)?)?;
    m.add_function(wrap_pyfunction!(plane_stage_apply, m)?)
}
