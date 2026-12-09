//! The project transforms' stages (`transforms::project`), by class name or registry name; their
//! construction-time checks are `stage_args_project_check`. Peak memory: the stage arguments.

use super::super::super::transforms::project::physics_mask::PhysicsMasking;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::loader_mask_py::LoaderMaskCore;
use super::stages::{Plan, over};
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
    Ok(match sk {
        K::PhysicsInformedMasking => {
            let core: PyRef<'_, LoaderMaskCore> = op.getattr("_native_mask")?.extract()?;
            let given = over(o, "mask")?
                .map(|m| {
                    m.call_method0("flatten")?
                        .call_method0("tolist")?
                        .extract::<Vec<f32>>()
                })
                .transpose()?;
            Box::new(PhysicsMasking {
                mask: core.inner.clone(),
                given,
            })
        }
        _ => return super::stage_args_project_b::stage(kind, sk, op, o, _plan),
    })
}
