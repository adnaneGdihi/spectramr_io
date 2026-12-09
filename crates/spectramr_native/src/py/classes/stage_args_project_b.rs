//! Project stages past `stage_args_project` (by class name or registry name).
//! Peak memory: the stage arguments.

use super::super::super::core::dtype::DType;
use super::super::super::transforms::project::foreground::ForegroundMask;
use super::super::super::transforms::project::layout::{
    ComplexToReal, CoordinateGrid, INTERLEAVED_DTYPE, MinimumSpatialSize, SelectMiddleSlice,
    SlabToChannel,
};
use super::super::super::transforms::project::multi_echo::BundleMultiEcho;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::lift_entries::borrow_tensor;
use super::stage_args_project::owner_rule;
use super::stage_args_project_check::{get, knobs};
use super::stages::Plan;
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The index of `op.<attr>` among `valid`; any other value raises with the attribute's name.
fn choice(op: &Bound<'_, PyAny>, attr: &str, valid: &[&str]) -> PyResult<usize> {
    let v: String = op.getattr(attr)?.extract()?;
    valid
        .iter()
        .position(|x| *x == v)
        .ok_or_else(|| PyValueError::new_err(format!("{attr} must be one of {valid:?}, got {v:?}")))
}

pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    Ok(match sk {
        K::ForegroundMaskExtractor => Box::new(ForegroundMask {
            source: op.getattr("source_image")?.extract()?,
            mask_name: op.getattr("mask_name")?.extract()?,
            threshold: op.getattr("threshold")?.extract()?,
        }),
        K::SlabToChannel => Box::new(SlabToChannel {
            include: op.getattr("include")?.extract()?,
            owner_axis: choice(op, "_flatten_when", &["width_above_one", "depth_above_one"])? == 0,
        }),
        K::BundleMultiEcho => {
            let o = o.ok_or_else(|| PyKeyError::new_err("echoes"))?;
            knobs(kind, o)?;
            let compute = match get(o, "compute")?.extract::<String>()?.as_str() {
                "float32" => DType::F32,
                "float64" => DType::F64,
                c => {
                    return Err(PyValueError::new_err(format!(
                        "compute must be float32 or float64, got {c:?}"
                    )));
                }
            };
            let echoes = get(o, "echoes")?
                .try_iter()?
                .map(|t| borrow_tensor(&t?, "echo", &mut _plan.held))
                .collect::<PyResult<_>>()?;
            Box::new(BundleMultiEcho {
                echoes,
                compute,
                te_len: get(o, "te_len")?.extract()?,
                validate: get(o, "validate")?.extract()?,
            })
        }
        K::SelectMiddleSlice => Box::new(SelectMiddleSlice {
            include: op.getattr("include")?.extract()?,
        }),
        K::ComplexToRealTransform => Box::new(ComplexToReal {
            keys: op.getattr("keys")?.extract()?,
            interleave: op.getattr("interleave")?.extract()?,
            narrow: owner_rule(op, "_interleaved_dtype", &INTERLEAVED_DTYPE)?,
        }),
        K::EnsureMinimumSpatialSize => Box::new(MinimumSpatialSize {
            min: op.getattr("min_size")?.extract()?,
        }),
        K::CoordinateGridTransform => {
            let c = op.getattr("config")?;
            Box::new(CoordinateGrid {
                enabled: c.getattr("enabled")?.extract()?,
                normalize: c.getattr("normalize")?.extract()?,
                batch: c.getattr("include_batch_dim")?.extract()?,
            })
        }
        _ => return super::stage_args_project_c::stage(kind, sk, op, o, _plan),
    })
}
