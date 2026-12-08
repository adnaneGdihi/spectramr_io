//! `Sim2RankDegradationTransform`'s stage: the owner's constructor checks that are not the
//! registry's (θ range, `seeding`, `input_keys`, the PE axis), then [`Sim2Rank`]. The `(source,
//! axis)` checks are [`degrade::check_name`]'s, so a planned or refused op raises by name here.

use super::super::super::degrade::{self, Opt, Source};
use super::super::super::transforms::project::sim2rank::Sim2Rank;
use super::super::degrade::{named_draws_of, opts_of};
use super::super::plane::err;
use super::stages::over;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// The `(θ, master)` parity injection: both keys or neither.
fn given(o: Option<&Bound<'_, PyDict>>) -> PyResult<Option<(f64, i128)>> {
    match (over(o, "theta")?, over(o, "master_seed")?) {
        (None, None) => Ok(None),
        (Some(t), Some(m)) => Ok(Some((t.extract()?, m.extract()?))),
        _ => Err(PyValueError::new_err(
            "Sim2RankDegradationTransform parity injection needs both theta and master_seed",
        )),
    }
}

pub(super) fn sim2rank(op: &Bound<'_, PyAny>, o: Option<&Bound<'_, PyDict>>) -> PyResult<Sim2Rank> {
    let source = Source::parse(&op.getattr("source")?.extract::<String>()?).map_err(err)?;
    let axis: String = op.getattr("axis")?.extract()?;
    degrade::check_name(source, &axis).map_err(err)?;
    let seeding: String = op.getattr("seeding")?.extract()?;
    if seeding != "per_sample" {
        return Err(PyValueError::new_err(format!(
            "Sim2RankDegradationTransform seeding={seeding:?} is not served on the plane; use \
             'per_sample' (the other seedings are not yet ported)."
        )));
    }
    let input_keys: Bound<'_, PyDict> = op.getattr("input_keys")?.cast_into()?;
    if !input_keys.is_empty() {
        return Err(PyValueError::new_err(format!(
            "Sim2RankDegradationTransform input_keys={input_keys} is not served on the plane yet \
             (the subject-image inputs of the registry ops)."
        )));
    }
    let (lo, hi): (f64, f64) = op.getattr("theta")?.extract()?;
    if !(0.0 <= lo && lo <= hi && hi <= 1.0) {
        return Err(PyValueError::new_err(format!(
            "Sim2RankDegradationTransform: theta must be a value or a (lo, hi) range in [0, 1]; \
             got ({lo}, {hi})"
        )));
    }
    let pe_w = match op.getattr("phase_encode_axis")?.extract::<i64>()? {
        -2 => true,
        -1 => false,
        other => {
            return Err(PyValueError::new_err(format!(
                "phase_encode_axis must be -1 or -2, got {other}"
            )));
        }
    };
    let axis_kwargs: Bound<'_, PyDict> = op.getattr("axis_kwargs")?.cast_into()?;
    let options: Vec<(String, Opt)> = opts_of(Some(&axis_kwargs))?;
    let recorded: Option<Bound<'_, PyDict>> =
        over(o, "draws")?.map(|d| d.cast_into()).transpose()?;
    let (draws, draws64) = named_draws_of(recorded.as_ref())?;
    Ok(Sim2Rank {
        draws,
        draws64,
        source,
        axis,
        theta: (lo, hi),
        pe_w,
        options,
        run_seed: op.getattr("run_seed")?.extract()?,
        given: given(o)?,
        record: op.getattr("parse_input")?.is_truthy()?,
    })
}
