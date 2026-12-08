//! Project stages past `stage_args_project` (by class name or registry name), and their
//! construction-time checks past `stage_args_project_check`, with the owners' messages.
//! Peak memory: the stage arguments.

use super::super::super::core::dtype::DType;
use super::super::super::masks::rep::Mode;
use super::super::super::transforms::project::foreground::ForegroundMask;
use super::super::super::transforms::project::layout::{
    ComplexToReal, CoordinateGrid, INTERLEAVED_DTYPE, MinimumSpatialSize, SelectMiddleSlice,
    SlabToChannel,
};
use super::super::super::transforms::project::multi_echo::BundleMultiEcho;
use super::super::super::transforms::project::rep_draw::{Given, Pattern};
use super::super::super::transforms::project::rep_masking::ComplementaryRepMasking;
use super::super::super::transforms::project::resample_ref::ResampleToReference;
use super::super::super::transforms::project::temporal::{FrameDropout, PhaseShift, TemporalFlip};
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage_kinds::{StageKind, StageKind as K, checked};
use super::lift_entries::borrow_tensor;
use super::stage_args_project::owner_rule;
use super::stage_args_project_check::{get, knobs};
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
        K::ForegroundMaskExtractor => Box::new(ForegroundMask {
            source: op.getattr("source_image")?.extract()?,
            mask_name: op.getattr("mask_name")?.extract()?,
            threshold: op.getattr("threshold")?.extract()?,
        }),
        K::PhaseShiftTransform => Box::new(PhaseShift {
            max_shift: op.getattr("max_shift")?.extract()?,
            keys: op.getattr("image_keys")?.extract()?,
            include_zero: op.getattr("include_zero")?.extract()?,
            given: over(o, "shift")?.map(|v| v.extract()).transpose()?,
        }),
        K::TemporalFlipTransform => Box::new(TemporalFlip {
            p: op.getattr("p")?.extract()?,
            keys: op.getattr("image_keys")?.extract()?,
            given: over(o, "u")?.map(|v| v.extract()).transpose()?,
        }),
        K::FrameDropoutTransform => Box::new(FrameDropout {
            rate: op.getattr("dropout_rate")?.extract()?,
            keys: op.getattr("image_keys")?.extract()?,
            only_input: op.getattr("only_input")?.extract()?,
            given: over(o, "keep")?
                .map(|v| v.call_method0("tolist")?.extract())
                .transpose()?,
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
        K::ResampleToReferenceTransform => {
            let o = o.ok_or_else(|| PyKeyError::new_err("name"))?;
            knobs(kind, o)?;
            Box::new(ResampleToReference {
                name: get(o, "name")?.extract()?,
                reference: get(o, "reference")?.extract()?,
                crop_pad: get(o, "crop_pad")?.extract()?,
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

/// The owner constructor's checks of `kind`'s `options`.
pub fn check(kind: &str, options: &Bound<'_, PyDict>) -> PyResult<()> {
    let float = options.py().import("builtins")?.getattr("float")?;
    match checked(kind) {
        Some(K::MetaTaskUndersample) => {
            knobs(kind, options)?;
            let a = get(options, "acceleration")?;
            let number = !a.is_instance_of::<pyo3::types::PyBool>()
                && a.extract::<f64>().is_ok_and(f64::is_finite);
            if !(a.is_none() || number) {
                return Err(PyValueError::new_err(format!(
                    "MetaTaskUndersample acceleration must be a finite number or None, got {}.",
                    a.repr()?
                )));
            }
        }
        Some(K::ComplementaryRepMasking) => {
            knobs(kind, options)?;
            let mode = get(options, "mode")?;
            let valid = Mode::NAMES;
            if !mode
                .extract::<String>()
                .is_ok_and(|m| valid.contains(&m.as_str()))
            {
                return Err(PyValueError::new_err(format!(
                    "complementary_rep_masking: unknown mode {}. Valid: {}.",
                    mode.repr()?,
                    super::super::super::sample::pyrepr::list(&valid)
                )));
            }
            let r = get(options, "acceleration")?;
            let a = float.call1((&r,))?.extract::<f64>()?;
            if a < 1.0 || a.is_nan() {
                return Err(PyValueError::new_err(format!(
                    "acceleration must be >= 1, got {}.",
                    r.repr()?
                )));
            }
            let cf = get(options, "center_fraction")?;
            let f: f64 = float.call1((&cf,))?.extract()?;
            if !(0.0..1.0).contains(&f) {
                return Err(PyValueError::new_err(format!(
                    "center_fraction must be in [0, 1), got {}.",
                    cf.repr()?
                )));
            }
        }
        _ => {
            return Err(PyKeyError::new_err(format!(
                "no project stage checks options for {kind:?}"
            )));
        }
    }
    Ok(())
}
