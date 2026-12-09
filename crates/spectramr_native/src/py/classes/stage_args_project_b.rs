//! Project stages past `stage_args_project` (by class name or registry name).
//! Peak memory: the stage arguments.

use super::super::super::masks::rep::Mode;
use super::super::super::transforms::project::rep_draw::{Given, Pattern};
use super::super::super::transforms::project::rep_masking::ComplementaryRepMasking;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K};
use super::stages::{Plan, over};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

fn bytes(v: Option<Bound<'_, PyAny>>) -> PyResult<Option<Vec<u8>>> {
    v.filter(|v| !v.is_none())
        .map(|m| {
            let flat: Vec<bool> = m
                .call_method0("flatten")?
                .call_method0("tolist")?
                .extract()?;
            Ok(flat.into_iter().map(u8::from).collect())
        })
        .transpose()
}

fn ints(v: Option<Bound<'_, PyAny>>) -> PyResult<Vec<i64>> {
    v.filter(|v| !v.is_none())
        .map(|p| p.call_method0("tolist")?.extract())
        .transpose()
        .map(Option::unwrap_or_default)
}

/// Per-slice owner draws: a list of dicts with `perm1`, `perm2`, `m1`, `again`.
fn given(o: Option<&Bound<'_, PyDict>>) -> PyResult<Option<Vec<Given>>> {
    let Some(list) = over(o, "draws")? else {
        return Ok(None);
    };
    let mut out = Vec::new();
    for d in list.try_iter()? {
        let d = d?.cast_into::<PyDict>()?;
        for k in d.keys() {
            let k: String = k.extract()?;
            if !["perm1", "perm2", "m1", "again"].contains(&k.as_str()) {
                return Err(PyKeyError::new_err(format!("draw {k:?}")));
            }
        }
        out.push(Given {
            perm1: ints(d.get_item("perm1")?)?,
            perm2: ints(d.get_item("perm2")?)?,
            m1: bytes(d.get_item("m1")?)?,
            again: bytes(d.get_item("again")?)?,
        });
    }
    Ok(Some(out))
}

pub fn stage<'py>(
    kind: &str,
    sk: StageKind,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    _plan: &mut Plan,
) -> PyResult<Box<dyn Stage>> {
    let value = |e: super::super::super::core::error::Error| PyValueError::new_err(e.to_string());
    Ok(match sk {
        K::ComplementaryRepMasking => {
            let name: String = op.getattr("pattern")?.extract()?;
            let mode: String = op.getattr("mode")?.extract()?;
            let (pattern, pattern_name) = Pattern::parse(&name).map_err(value)?;
            Box::new(ComplementaryRepMasking {
                acceleration: op.getattr("acceleration")?.extract()?,
                center_fraction: op.getattr("center_fraction")?.extract()?,
                mode: Mode::parse(&mode).map_err(value)?,
                seed: op.getattr("seed")?.extract()?,
                pattern,
                pattern_name,
                given: given(o)?,
            })
        }
        _ => return super::stage_args_project_d::stage(kind, sk, op, o),
    })
}
