//! Project stages past `stage_args_project_d`, by class name; overrides are refused when
//! misspelt.
//! Peak memory: the stage arguments.

use super::super::super::transforms::project::meta_task::MetaTaskUndersample;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::super::plane::err;
use super::stage_args_project_check::known_keys;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
) -> PyResult<Box<dyn Stage>> {
    Ok(match sk {
        K::MetaTaskUndersample => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &[]))?;
            let acceleration = op.getattr("acceleration")?;
            let acceleration = (!acceleration.is_none())
                .then(|| acceleration.extract::<f64>())
                .transpose()?;
            Box::new(MetaTaskUndersample::new(acceleration).map_err(err)?)
        }
        _ => {
            return Err(PyKeyError::new_err(format!(
                "{kind:?} is registered as {sk:?} but no stage_args arm builds it"
            )));
        }
    })
}
