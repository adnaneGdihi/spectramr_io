//! Project stages past `stage_args_project_c` (family 6: the hardware unwarp), by class name; a
//! parity injection it does not take is refused.
//! Peak memory: the stage arguments (the unwarp's basis blocks).

use super::super::super::transforms::project::hardware_field::Block;
use super::super::super::transforms::project::hardware_unwarp::HardwareUnwarp;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::stage_args_project_check::known_keys;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn unwarp(op: &Bound<'_, PyAny>) -> PyResult<HardwareUnwarp> {
    let blocks = (op.getattr("_blocks")?.try_iter()?)
        .map(|b| {
            let (exps, poly, coeffs): (Vec<[u32; 3]>, Vec<f64>, Vec<f64>) = b?.extract()?;
            if poly.len() != exps.len() * coeffs.len() {
                return Err(PyValueError::new_err(format!(
                    "HardwareUnwarp block: {} polynomial values for {} fields of {} monomials",
                    poly.len(),
                    coeffs.len(),
                    exps.len()
                )));
            }
            Ok(Block { exps, poly, coeffs })
        })
        .collect::<PyResult<Vec<Block>>>()?;
    Ok(HardwareUnwarp {
        image_key: op.getattr("image_key")?.extract()?,
        apply_jacobian: op.getattr("apply_jacobian")?.extract()?,
        displacement_key: op.getattr("displacement_key")?.extract()?,
        chunk_size: op.getattr("chunk_size")?.extract()?,
        blocks,
        center: op.getattr("_center")?.extract()?,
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
        K::HardwareUnwarp => {
            o.map_or(Ok(()), |o| known_keys(kind, o, &[]))?;
            Box::new(unwarp(op)?)
        }
        _ => return super::stage_args_project_e::stage(kind, sk, op, o),
    })
}
