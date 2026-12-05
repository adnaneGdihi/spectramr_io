//! The project transforms' stages (`transforms::project`), by class name or registry name, and
//! `plane_project_check`, the construction-time validation the Python shells call so a bad knob
//! raises where and as the owner's constructor raises it (messages print the value as given).
//! Peak memory: the stage arguments.

use super::super::super::transforms::project::bookkeeping::{
    EnsureSpatialConsistency, KSpaceToInput, NoOp, RefuseSpatialAugmentationOfPaddedSlice,
    StampAcquiredExtent, SyncSubjectAttributes,
};
use super::super::super::transforms::project::coils::{CoilKeep, Rule};
use super::super::super::transforms::stage::Stage;
use super::stage_args::int;
use super::stages::{Plan, over};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// `EVAL_KEEP_REFERENCES` (`data.coils.eval_keep_reference`).
const EVAL_KEEP_REFERENCES: [&str; 2] = ["full", "subset"];

/// The stage `kind` names for project transform `op`.
pub fn stage<'py>(
    kind: &str,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    Ok(match kind {
        "StampAcquiredExtent" => Box::new(StampAcquiredExtent),
        "RefuseSpatialAugmentationOfPaddedSlice" => {
            Box::new(RefuseSpatialAugmentationOfPaddedSlice)
        }
        "_NoOpTransform" => Box::new(NoOp),
        "_SyncSubjectAttributes" => Box::new(SyncSubjectAttributes),
        "_KSpaceToInputTransform" => Box::new(KSpaceToInput),
        "EnsureSpatialConsistency" => {
            let np = op.py().import("numpy")?;
            let a = np
                .call_method1(
                    "asarray",
                    (op.getattr("reference_affine")?, np.getattr("float64")?),
                )?
                .call_method0("tolist")?;
            let rows: Vec<[f64; 4]> = a.extract()?;
            let affine: [[f64; 4]; 4] = rows.try_into().map_err(|_| {
                PyValueError::new_err("EnsureSpatialConsistency reference_affine must be 4x4")
            })?;
            Box::new(EnsureSpatialConsistency { affine })
        }
        "CoilSubset" | "coil_subset" | "CoilDropout" | "coil_dropout" => {
            let rule = if matches!(kind, "CoilSubset" | "coil_subset") {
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
        other => {
            return Err(PyKeyError::new_err(format!(
                "no plane stage is registered as {other:?}"
            )));
        }
    })
}

fn knobs<'py>(kind: &str, given: &Bound<'py, PyDict>, allowed: &[&str]) -> PyResult<()> {
    for k in given.keys() {
        let k: String = k.extract()?;
        if !allowed.contains(&k.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{kind} has no option {k:?}; its options are {allowed:?}"
            )));
        }
    }
    Ok(())
}

fn get<'py>(d: &Bound<'py, PyDict>, k: &str) -> PyResult<Bound<'py, PyAny>> {
    d.get_item(k)?
        .ok_or_else(|| PyKeyError::new_err(k.to_owned()))
}

/// The owner constructor's checks of `kind`'s `options` (unknown options refused).
#[pyfunction]
fn plane_project_check(kind: &str, options: &Bound<'_, PyDict>) -> PyResult<()> {
    let builtins = options.py().import("builtins")?;
    match kind {
        "CoilDropout" => {
            knobs(kind, options, &["probability", "min_coils"])?;
            let (p, m) = (get(options, "probability")?, get(options, "min_coils")?);
            let pf: f64 = builtins.getattr("float")?.call1((&p,))?.extract()?;
            if !(0.0..1.0).contains(&pf) {
                return Err(PyValueError::new_err(format!(
                    "coil_dropout probability must be in [0, 1), got {}.",
                    p.str()?
                )));
            }
            if int(&m)? < 1 {
                return Err(PyValueError::new_err(format!(
                    "coil_dropout min_coils must be >= 1, got {}.",
                    m.str()?
                )));
            }
        }
        "CoilSubset" => {
            knobs(kind, options, &["keep", "reference"])?;
            let keep = get(options, "keep")?;
            let indices: Vec<i64> = keep
                .try_iter()?
                .map(|i| int(&i?))
                .collect::<PyResult<_>>()?;
            let unique = indices
                .iter()
                .enumerate()
                .all(|(i, v)| !indices[..i].contains(v));
            if indices.is_empty() || indices.iter().any(|&i| i < 0) || !unique {
                let shown = builtins.getattr("list")?.call1((&keep,))?;
                return Err(PyValueError::new_err(format!(
                    "coil_subset keep must be unique indices >= 0, got {}.",
                    shown.str()?
                )));
            }
            let reference = get(options, "reference")?;
            let known = match reference.extract::<String>() {
                Ok(r) => EVAL_KEEP_REFERENCES.contains(&r.as_str()),
                Err(_) => false,
            };
            if !known {
                return Err(PyValueError::new_err(format!(
                    "coil_subset reference must be one of ['full', 'subset'], got {}.",
                    reference.repr()?
                )));
            }
        }
        other => {
            return Err(PyKeyError::new_err(format!(
                "no project stage checks options for {other:?}"
            )));
        }
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(plane_project_check, m)?)
}
