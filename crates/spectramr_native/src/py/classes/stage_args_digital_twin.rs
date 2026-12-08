//! `DigitalTwinDegradation`'s stage: the owner's constructor choices the plane serves (seeding,
//! PE axis, markers off), then [`DigitalTwin`] over the shell's plan (`twin_plan.py`: the stages at
//! their effective severity and the twin's levels). Anything else raises by name here.

use super::super::super::degrade::{Opt, TwinPlan};
use super::super::super::transforms::project::digital_twin::DigitalTwin;
use super::super::degrade::opts_of;
use super::stages::over;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

pub(super) fn digital_twin(
    op: &Bound<'_, PyAny>,
    o: Option<&Bound<'_, PyDict>>,
) -> PyResult<DigitalTwin> {
    let seeding: String = op.getattr("seeding")?.extract()?;
    if seeding != "per_sample" {
        return Err(PyValueError::new_err(format!(
            "DigitalTwinDegradation seeding={seeding:?} is not served on the plane; use \
             'per_sample' (a pass index is not a plane draw key, and 'unseeded' is not \
             reproducible)."
        )));
    }
    if !op.getattr("degradation_only")?.is_truthy()? {
        return Err(PyValueError::new_err(
            "DigitalTwinDegradation degradation_only=False is not served on the plane: marker \
             embedding and the coil-map RSS path are not ported.",
        ));
    }
    let pe_w = match op.getattr("pe_axis")?.extract::<String>()?.as_str() {
        "W" => true,
        "H" => false,
        other => {
            return Err(PyValueError::new_err(format!(
                "DigitalTwinDegradation pe_axis must be 'W' or 'H', got {other:?}"
            )));
        }
    };
    let levels: Bound<'_, PyDict> = op.getattr("plan_levels")?.cast_into()?;
    let levels: Vec<(String, Opt)> = opts_of(Some(&levels))?;
    let stages: Vec<(String, f64)> = op.getattr("plan_stages")?.extract()?;
    let given = over(o, "master_seed")?.map(|m| m.extract()).transpose()?;
    Ok(DigitalTwin {
        pe_w,
        plan: TwinPlan { stages, levels },
        run_seed: op.getattr("run_seed")?.extract()?,
        given,
    })
}
