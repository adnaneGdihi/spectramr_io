//! `CoilSubset` and `CoilDropout` on the device. The keep set of each item comes from the
//! options (subset) or the item's stream key (dropout) on the host, so every shape and every
//! dropped coil is known here; the body multiplies coil data by keep (torch's `x * keep`, a
//! complex by `w + 0i`), renormalises the maps to unit RSS, masks the noise covariance and
//! writes `coil_keep`. An item that keeps every coil is copied, as the owner skips the product.
//!
//! Tables: per item `coils` keep bytes, then per item an any-dropped byte. Params:
//! `[coils, n_coil_keys, maps_kind, magnitude_kind, has_noise, has_reference]` with the reads
//! in that order: coil keys, the maps key, the magnitude maps, the covariance, `target`.

use super::super::super::coils::dropout::{dropout_keep_stream, subset_keep};
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::rng::Stream;
use super::super::super::sample::pyrepr;
use super::super::project::coils::{
    COIL_KEEP_KEY, CoilKeep, FULL_COIL_REFERENCE_KEY, MAGNITUDE_MAPS, MAPS, NOISE, Rule, WHITENED,
};
use super::super::project::coils_spec::{CoilDropoutStage, CoilSubsetStage};
use super::{Call, Output, Plan, TensorDesc, batch, build, input};

fn stage(call: &Call, k: usize) -> Result<CoilKeep> {
    let o = call.items[k].clone();
    Ok(if call.name == "CoilSubset" {
        build::<CoilSubsetStage>(o)?.0
    } else {
        build::<CoilDropoutStage>(o)?.0
    })
}

fn keep_of(call: &Call, k: usize, s: &CoilKeep, coils: usize) -> Result<Vec<bool>> {
    let mut keep = vec![false; coils];
    match &s.rule {
        Rule::Subset(i) => subset_keep(i, &mut keep)?,
        Rule::Dropout {
            probability,
            min_coils,
        } => {
            let seed = call.seeds.and_then(|v| v.get(k)).ok_or_else(|| {
                Error::Value("CoilDropout: the device draw needs the items' stream keys".into())
            })?;
            let st = Stream::from_owner_seed(*seed);
            dropout_keep_stream(&st, 0, *probability, *min_coils, &mut keep)?;
        }
    }
    Ok(keep)
}

/// The float kind of coil data: 0 f32, 1 f64, 2 c64, 3 c128 (`masked`'s `by_float!`).
fn kind(name: &str, t: &TensorDesc) -> Result<f64> {
    Ok(match t.dtype {
        DType::F32 => 0.0,
        DType::F64 => 1.0,
        DType::C64 => 2.0,
        DType::C128 => 3.0,
        d => {
            return Err(Error::Type(format!(
                "{name} must be float or complex, not {}",
                d.name()
            )));
        }
    })
}

/// The owner's `_masked` shape check of coil key `name` (its host shape after the batch axis).
fn check_coils(name: &str, t: &TensorDesc, coils: usize) -> Result<()> {
    let per = if t.dtype.is_complex() || name == MAGNITUDE_MAPS {
        1
    } else {
        2
    };
    let mut sh: Vec<usize> = t.shape[1..].to_vec();
    if sh.len() == 3 {
        sh.push(1);
    }
    if sh.len() != 4 || sh[0] != per * coils {
        let shown: Vec<f64> = sh.iter().map(|&d| d as f64).collect();
        return Err(Error::Value(format!(
            "coil subset cannot mask '{name}': shape {} is not {coils} coils ({} channels). Name it \
             in NON_COIL_KEYS if it is not coil data.",
            pyrepr::tuple(&shown, true),
            per * coils
        )));
    }
    Ok(())
}

pub fn describe(call: &Call) -> Result<Plan> {
    if WHITENED
        .iter()
        .any(|k| call.inputs.iter().any(|(n, _)| n == k))
    {
        return Err(Error::Value(
            "coil subset ran after coil_whitening; the whitener of the kept coils is derived \
             from Sigma_KK, so the subset must precede it."
                .into(),
        ));
    }
    if call.inputs.iter().any(|(n, _)| n == COIL_KEEP_KEY) {
        return Err(Error::Value(format!(
            "'{COIL_KEEP_KEY}' is already set; two coil subsets in one chain."
        )));
    }
    let b = batch(call)?;
    let x = input(call, "input")?;
    let coils = if x.dtype.is_complex() {
        x.shape[1]
    } else {
        x.shape[1] / 2
    };
    let stages: Vec<CoilKeep> = (0..b).map(|k| stage(call, k)).collect::<Result<_>>()?;
    let s = &stages[0];
    let mut keep = Vec::with_capacity(b * coils);
    let mut any = Vec::with_capacity(b);
    for (k, st) in stages.iter().enumerate() {
        if (&st.non_coil, st.full_reference) != (&s.non_coil, s.full_reference) {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share the stage's options",
                call.name
            )));
        }
        let kp = keep_of(call, k, st, coils)?;
        any.push(u8::from(!kp.iter().all(|&v| v)));
        keep.extend(kp.into_iter().map(u8::from));
    }
    let dropped = any.contains(&1);
    let rank = x.shape.len();
    let mut plan = Plan::default();
    let out = |plan: &mut Plan, k: &str, t: &TensorDesc| {
        plan.reads.push(k.into());
        plan.outputs.push(Output {
            key: k.into(),
            shape: t.shape.clone(),
            dtype: t.dtype,
        });
    };
    let mut n_coil = 0;
    if dropped {
        for (k, t) in call.inputs {
            let image = t.shape.len() == rank && rank >= 4;
            if !image || s.non_coil.contains(k) || k == MAPS || k == MAGNITUDE_MAPS {
                continue;
            }
            check_coils(k, t, coils)?;
            kind(k, t)?;
            out(&mut plan, k, t);
            n_coil += 1;
        }
    }
    let mut params = vec![coils as f64, n_coil as f64, -1.0, -1.0, 0.0, 0.0];
    let maps = [MAPS, MAGNITUDE_MAPS]
        .into_iter()
        .find(|k| call.inputs.iter().any(|(n, _)| n == k));
    if let Some(key) = maps.filter(|_| dropped) {
        let t = input(call, key)?;
        check_coils(key, t, coils)?;
        params[2] = kind("maps", t)?;
        if params[2] == 3.0 {
            return Err(Error::Unsupported(format!(
                "{}: complex128 maps renormalised to unit RSS need a device float64 |z|",
                call.name
            )));
        }
        out(&mut plan, key, t);
        if key == MAPS
            && let Some((_, m)) = call.inputs.iter().find(|(n, _)| n == MAGNITUDE_MAPS)
        {
            {
                if !m.dtype.is_complex() && !t.dtype.is_complex() {
                    return Err(Error::Type(format!(
                        "maps must be complex, not {}",
                        t.dtype.name()
                    )));
                }
                params[3] = if m.dtype.is_complex() { 1.0 } else { 0.0 };
                plan.reads.push(MAGNITUDE_MAPS.into());
                let dtype = if m.dtype.is_complex() {
                    t.dtype
                } else {
                    real_of(t.dtype)
                };
                plan.outputs.push(Output {
                    key: MAGNITUDE_MAPS.into(),
                    shape: t.shape.clone(),
                    dtype,
                });
            }
        }
    }
    if let Some((k, t)) = call
        .inputs
        .iter()
        .find(|(n, _)| n == NOISE)
        .filter(|_| dropped)
        && t.dtype != DType::Bool
    {
        {
            kind(k, t)?;
            out(&mut plan, k, t);
            params[4] = 1.0;
        }
    }
    if let Some((_, t)) = call
        .inputs
        .iter()
        .find(|(n, _)| n == "target")
        .filter(|_| s.full_reference)
    {
        plan.reads.push("target".into());
        plan.outputs.push(Output {
            key: FULL_COIL_REFERENCE_KEY.into(),
            shape: t.shape.clone(),
            dtype: t.dtype,
        });
        params[5] = 1.0;
    }
    plan.outputs.push(Output {
        key: COIL_KEEP_KEY.into(),
        shape: vec![b, coils],
        dtype: DType::Bool,
    });
    keep.extend(any);
    plan.tables = keep;
    plan.params = params;
    Ok(plan)
}

fn real_of(d: DType) -> DType {
    if d == DType::C128 {
        DType::F64
    } else {
        DType::F32
    }
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, file_id: &str) -> String {
    format!("{file_id}: coil subset status {code}")
}
