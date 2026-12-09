//! `replay=` of a stage call: `{op: {role: value}}`, the draws the caller injects, into the
//! scope's replay store. Injection is checked against the table of replayable draws.

use super::super::super::rng::replay::{REPLAYABLE, Replay};
use super::super::plane::err;
use super::meta_py::meta_in;
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub fn injected(replay: Option<&Bound<'_, PyDict>>) -> PyResult<Replay> {
    let mut store = Replay::new(REPLAYABLE);
    let Some(ops) = replay else { return Ok(store) };
    for (op, roles) in ops.iter() {
        let op: String = op.extract()?;
        let roles = roles.cast::<PyDict>().map_err(|_| {
            PyTypeError::new_err(format!("replay[{op:?}] must be a dict of role to value"))
        })?;
        for (role, value) in roles.iter() {
            let role: String = role.extract()?;
            let value = meta_in(&value, false)?.ok_or_else(|| {
                PyTypeError::new_err(format!("replay value {op}.{role} is not a plain value"))
            })?;
            store.inject(&op, &role, value).map_err(|r| err(r.into()))?;
        }
    }
    Ok(store)
}
