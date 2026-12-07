//! Project stages past `stage_args_project_c` (family 6: the joint rotation), by class name;
//! parity injections (`given`) are refused when misspelt.

use super::super::super::transforms::project::joint_rotation::{Element, JointRotation};
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::super::plane::err;
use super::stage_args_project_check::known_keys;
use super::stages::over;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn rotation(op: &Bound<'_, PyAny>, o: Option<&Bound<'_, PyDict>>) -> PyResult<JointRotation> {
    let group: String = op.getattr("group")?.extract()?;
    let dist: String = op.getattr("angle_distribution")?.extract()?;
    let given = match (over(o, "angle")?, over(o, "shift")?) {
        (None, None) => None,
        (Some(a), s) => Some(Element {
            angle: a.extract()?,
            shift: s.map(|s| s.extract()).transpose()?.unwrap_or((0, 0)),
        }),
        (None, Some(_)) => {
            return Err(PyValueError::new_err(
                "JointKSpaceImageRotation parity injection needs the angle with the shift",
            ));
        }
    };
    Ok(JointRotation {
        se2: JointRotation::parse(&group, &dist).map_err(err)?,
        max_shift_px: op.getattr("max_shift_px")?.extract()?,
        seed: op.getattr("seed")?.extract()?,
        run_seed: op.getattr("run_seed")?.extract()?,
        include_keys: op.getattr("include_keys")?.extract()?,
        given,
    })
}

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
) -> PyResult<Box<dyn Stage>> {
    Ok(match sk {
        K::JointKSpaceImageRotation => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &["angle", "shift"]))?;
            Box::new(rotation(op, o)?)
        }
        _ => {
            return Err(PyKeyError::new_err(format!(
                "no plane stage is registered as {kind:?}"
            )));
        }
    })
}
