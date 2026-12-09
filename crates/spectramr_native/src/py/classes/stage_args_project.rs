//! The project transforms' stages (`transforms::project`); every one now builds from the table, so
//! this only forwards. Peak memory: none.

use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::StageKind;
use super::stages::Plan;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    super::stage_args_project_e::stage(kind, sk, op, o)
}
