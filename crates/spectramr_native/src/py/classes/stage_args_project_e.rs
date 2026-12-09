//! The refusal for a kind no build serves. Peak memory: none.

use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::StageKind;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    _op: &Bound<'py, PyAny>,
    _o: Option<&Bound<'py, PyDict>>,
) -> PyResult<Box<dyn Stage>> {
    Err(PyKeyError::new_err(format!(
        "{kind:?} is registered as {sk:?} but no stage_args arm builds it"
    )))
}
