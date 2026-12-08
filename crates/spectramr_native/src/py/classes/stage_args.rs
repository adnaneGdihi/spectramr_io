//! The dispatch of stages, by the `StageKind` of `transforms/stage_kinds.rs`: a stock plane
//! transform's attributes (or the `overrides` its Python `apply_transform` derived) -> its
//! `transforms::stage`. None means the call needs Python inputs
//! the transform must derive itself (it then runs as a Python step). The intensity operations
//! are here, the spatial ones in `stage_args_spatial`. Each argument is read the way the
//! operation's Python `apply_transform` read it (`int(...)`, `float(...)`, `to_tuple`).
//! Peak memory: the stage arguments (mask tensors are borrowed, not copied).

use super::super::super::sample::args::{Args, Spec};
use super::super::super::sample::subject::Meta;
use super::super::super::transforms::stage::Stage;
use super::super::super::transforms::stage::artifacts::{
    Ghosting, RandomGhosting, RandomSpike, Spike,
};
use super::super::super::transforms::stage::filters::{Blur, RandomBlur, RescaleIntensity};
use super::super::super::transforms::stage::gamma_bias::{
    BiasField, Channels, Gamma, RandomBiasField, RandomGamma,
};
use super::super::super::transforms::stage::intensity::{Noise, RandomNoise, ZNormalization};
use super::super::super::transforms::stage_kinds::{Build, StageKind as K, row};
use super::super::plane::err;
use super::meta_py::meta_in;
use super::stage_args_spatial as spatial;
use super::stages::{Plan, masks, over, per_image, select};
use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyString};

pub fn range(v: &Bound<'_, PyAny>) -> PyResult<(f64, f64)> {
    v.extract()
}

/// `int(v)`, as the operations convert their per-image integers.
pub fn int(v: &Bound<'_, PyAny>) -> PyResult<i64> {
    v.py()
        .import("builtins")?
        .getattr("int")?
        .call1((v,))?
        .extract()
}

/// `int(v) & (2**64 - 1)`, as `Noise` turns a seed into the stream key.
fn seed(v: &Bound<'_, PyAny>) -> PyResult<u64> {
    let i = v.py().import("builtins")?.getattr("int")?.call1((v,))?;
    i.bitand(u64::MAX)?.extract()
}

/// A number, or the floats of an iterable (not a string), as `to_tuple` reads it.
fn channels(v: &Bound<'_, PyAny>) -> PyResult<Channels> {
    if v.is_instance_of::<PyString>() || v.is_instance_of::<PyBytes>() || v.try_iter().is_err() {
        return Ok(Channels::One(v.extract()?));
    }
    Ok(Channels::Each(floats(v)?))
}

pub fn floats(v: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    v.try_iter()?.map(|x| x?.extract::<f64>()).collect()
}

fn opt_float(v: &Bound<'_, PyAny>) -> PyResult<Option<f64>> {
    if v.is_none() {
        Ok(None)
    } else {
        Ok(Some(v.extract()?))
    }
}

/// `np.asarray(v).astype(float64).reshape(-1, 3)` as rows; none when `len(v) == 0`.
fn rows(v: &Bound<'_, PyAny>) -> PyResult<Vec<[f64; 3]>> {
    let np = v.py().import("numpy")?;
    let a = np.call_method1("asarray", (v,))?;
    if a.len()? == 0 {
        return Ok(Vec::new());
    }
    let f = a
        .call_method1("astype", (np.getattr("float64")?,))?
        .call_method1("reshape", (-1, 3))?;
    f.call_method0("tolist")?.extract()
}

/// The stage a `built` row makes from the call's `overrides`, which are its options.
fn built(
    build: Build,
    spec: &'static Spec,
    o: Option<&Bound<'_, PyDict>>,
) -> PyResult<Box<dyn Stage>> {
    let first = spec
        .options
        .iter()
        .find(|o| o.required)
        .map_or("", |o| o.name);
    let o = o.ok_or_else(|| PyKeyError::new_err(first.to_owned()))?;
    let given = o
        .iter()
        .map(|(k, v)| {
            Ok((
                k.extract::<String>()?,
                meta_in(&v, false)?.unwrap_or(Meta::None),
            ))
        })
        .collect::<PyResult<Vec<_>>>()?;
    let args = Args::new(spec, &given).map_err(|r| err(r.into()))?;
    let stage = build(&args).map_err(|r| err(r.into()))?;
    args.finish().map_err(|r| err(r.into()))?;
    Ok(stage)
}

static NO_OPTIONS: Spec = Spec {
    name: "",
    options: &[],
};

/// The stage of a `unit` row: it reads no option, and any override of the call is ignored.
fn unit(build: Build) -> PyResult<Box<dyn Stage>> {
    let args = Args::new(&NO_OPTIONS, &[]).map_err(|r| err(r.into()))?;
    build(&args).map_err(|r| err(r.into()))
}

/// The stage `kind` names for `op`; None when this call needs Python inputs.
pub fn stage<'py>(
    kind: &str,
    op: &Bound<'py, PyAny>,
    o: Option<&Bound<'py, PyDict>>,
    plan: &mut Plan,
) -> PyResult<Option<Box<dyn Stage>>> {
    let Some(r) = row(kind) else {
        return Err(PyKeyError::new_err(format!(
            "no plane stage is registered as {kind:?}"
        )));
    };
    match (r.build, r.spec) {
        (Some(build), Some(spec)) => return built(build, spec, o).map(Some),
        (Some(build), None) => return unit(build).map(Some),
        _ => {}
    }
    let sk = r.kind;
    let record = op.getattr("parse_input")?.is_truthy()?;
    let invert = || -> PyResult<bool> { op.getattr("invert_transform")?.is_truthy() };
    let s: Box<dyn Stage> = match sk {
        K::ZNormalization | K::RescaleIntensity => {
            let masks = match over(o, "masks")? {
                Some(m) => Some(masks(&m, plan)?),
                None if !op.getattr("masking_method")?.is_none() => return Ok(None),
                None => None,
            };
            if sk == K::ZNormalization {
                Box::new(ZNormalization {
                    select: select(op)?,
                    masks,
                })
            } else {
                let in_min_max = op.getattr("in_min_max")?;
                Box::new(RescaleIntensity {
                    percentiles: op.getattr("percentiles")?.extract()?,
                    out_min_max: (
                        op.getattr("out_min")?.extract()?,
                        op.getattr("out_max")?.extract()?,
                    ),
                    in_min_max: if in_min_max.is_none() {
                        None
                    } else {
                        Some(range(&in_min_max)?)
                    },
                    masks,
                    select: select(op)?,
                })
            }
        }
        K::Noise => Box::new(Noise {
            mean: per_image(&op.getattr("noise_mean")?, |v| v.extract())?,
            std: per_image(&op.getattr("noise_std")?, |v| v.extract())?,
            seed: per_image(&op.getattr("seed")?, seed)?,
            invert: invert()?,
            select: select(op)?,
        }),
        K::RandomNoise => Box::new(RandomNoise {
            mean_range: range(&op.getattr("mean_range")?)?,
            std_range: range(&op.getattr("std_range")?)?,
            select: select(op)?,
            record,
        }),
        K::Gamma => Box::new(Gamma {
            gamma: per_image(&op.getattr("gamma")?, channels)?,
            invert: invert()?,
            select: select(op)?,
        }),
        K::RandomGamma => Box::new(RandomGamma {
            log_range: range(&op.getattr("log_gamma_range")?)?,
            select: select(op)?,
            record,
        }),
        K::BiasField => Box::new(BiasField {
            coefficients: per_image(&op.getattr("coefficients")?, floats)?,
            order: per_image(&op.getattr("order")?, |v| Ok(int(v)? as usize))?,
            invert: invert()?,
            select: select(op)?,
        }),
        K::RandomBiasField => Box::new(RandomBiasField {
            range: range(&op.getattr("coefficients_range")?)?,
            order: int(&op.getattr("order")?)? as usize,
            select: select(op)?,
            record,
        }),
        K::Blur => Box::new(Blur {
            std: per_image(&op.getattr("std")?, |v| match channels(v)? {
                Channels::One(x) => Ok(vec![x]),
                Channels::Each(x) => Ok(x),
            })?,
            select: select(op)?,
        }),
        K::RandomBlur => Box::new(RandomBlur {
            ranges: op.getattr("std_ranges")?.extract()?,
            select: select(op)?,
            record,
        }),
        K::Ghosting => Box::new(Ghosting {
            num_ghosts: per_image(&op.getattr("num_ghosts")?, |v| Ok(int(v)? as u64))?,
            axis: per_image(&op.getattr("axis")?, |v| Ok(int(v)? as u64))?,
            intensity: per_image(&op.getattr("intensity")?, |v| v.extract())?,
            restore: per_image(&op.getattr("restore")?, opt_float)?,
            select: select(op)?,
        }),
        K::RandomGhosting => {
            let mut axes = Vec::new();
            for a in op.getattr("axes")?.try_iter()? {
                let a = a?;
                if a.is_instance_of::<PyString>() {
                    if over(o, "orientation_checked")?.is_none() {
                        return Ok(None);
                    }
                    continue;
                }
                axes.push(int(&a)? as u64);
            }
            let (lo, hi): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
                op.getattr("num_ghosts_range")?.extract()?;
            let restore = op.getattr("restore")?;
            Box::new(RandomGhosting {
                num_ghosts: (int(&lo)? as u64, int(&hi)? as u64),
                axes,
                intensity: range(&op.getattr("intensity_range")?)?,
                restore: if restore.is_none() {
                    None
                } else {
                    Some(range(&restore)?)
                },
                select: select(op)?,
                record,
            })
        }
        K::Spike => Box::new(Spike {
            positions: per_image(&op.getattr("spikes_positions")?, rows)?,
            intensity: per_image(&op.getattr("intensity")?, |v| v.extract())?,
            invert: invert()?,
            select: select(op)?,
        }),
        K::RandomSpike => {
            let (lo, hi): (Bound<'_, PyAny>, Bound<'_, PyAny>) =
                op.getattr("num_spikes_range")?.extract()?;
            Box::new(RandomSpike {
                num_spikes: (int(&lo)? as u64, int(&hi)? as u64),
                intensity: range(&op.getattr("intensity_range")?)?,
                select: select(op)?,
                record,
            })
        }
        _ => return spatial::stage(kind, sk, op, o, plan, record),
    };
    Ok(Some(s))
}
