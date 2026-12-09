//! Project stages past `stage_args_project_d` (family 4: the non-Cartesian and MRF spiral simulations), by class
//! name; parity injections (`given`) are refused when misspelt.
//! Peak memory: the stage arguments (the injected noise).

use super::super::super::transforms::project::meta_task::MetaTaskUndersample;
use super::super::super::transforms::project::mrf_spiral::MrfSpiral;
use super::super::super::transforms::project::non_cartesian::NonCartesian;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::super::plane::err;
use super::non_cartesian_py::{MrfSpiralCore, NonCartesianCore};
use super::stage_args_project_check::known_keys;
use super::stages::over;
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn non_cartesian(op: &Bound<'_, PyAny>, o: Option<&Bound<'_, PyDict>>) -> PyResult<NonCartesian> {
    let given = over(o, "noise")?
        .map(|d| d.extract::<(Vec<f32>, Vec<f32>)>())
        .transpose()?;
    let core: PyRef<'_, NonCartesianCore> = op.getattr("_native_core")?.extract()?;
    Ok(NonCartesian {
        acquisitions: core.inner.clone(),
        im_size: op.getattr("_im_size")?.extract()?,
        enable_noise: op.getattr("enable_noise")?.extract()?,
        noise_level: op.getattr("noise_level")?.extract()?,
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
        K::NonCartesianSimulationTransform => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &["noise"]))?;
            Box::new(non_cartesian(op, o)?)
        }
        K::MRFSpiralTrajectorySimulation => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &[]))?;
            let core: PyRef<'_, MrfSpiralCore> = op.getattr("_native_core")?.extract()?;
            Box::new(MrfSpiral {
                windows: core.inner.clone(),
            })
        }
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
