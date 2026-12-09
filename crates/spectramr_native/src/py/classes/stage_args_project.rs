//! The project transforms' stages (`transforms::project`), by class name or registry name; their
//! construction-time checks are `stage_args_project_check`. Peak memory: the stage arguments.

use super::super::super::transforms::project::coils::{CoilKeep, Rule};
use super::super::super::transforms::project::physics_mask::PhysicsMasking;
use super::super::super::transforms::project::undersample::ImageUndersampling;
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
        K::CoilSubset | K::CoilDropout => {
            let rule = if sk == K::CoilSubset {
                Rule::Subset(op.getattr("kept_coils")?.extract()?)
            } else {
                Rule::Dropout {
                    probability: op.getattr("drop_probability")?.extract()?,
                    min_coils: op.getattr("min_coils")?.extract()?,
                }
            };
            let full_reference = matches!(rule, Rule::Subset(_))
                && op.getattr("reference")?.extract::<String>()? == "full";
            let given = over(o, "keep")?
                .map(|k| k.call_method0("tolist")?.extract::<Vec<bool>>())
                .transpose()?;
            Box::new(CoilKeep {
                rule,
                full_reference,
                non_coil: op.getattr("_non_coil_keys")?.extract()?,
                given,
            })
        }
        K::RetrospectiveImageUndersampling => {
            let given = over(o, "mask")?
                .map(|m| {
                    let flat = m.call_method0("flatten")?.call_method0("tolist")?;
                    let v: Vec<f64> = flat.extract()?;
                    Ok::<_, PyErr>(v.iter().map(|&x| u8::from(x != 0.0)).collect::<Vec<u8>>())
                })
                .transpose()?;
            Box::new(ImageUndersampling {
                acceleration: op.getattr("acceleration")?.extract()?,
                center_fraction: op.getattr("center_fraction")?.extract()?,
                mask_type: op.getattr("mask_type")?.getattr("value")?.extract()?,
                image_key: op.getattr("image_key")?.extract()?,
                given,
            })
        }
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
