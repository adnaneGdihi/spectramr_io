//! The repetition-group heads that only move data, on a batch (`heads`' copies): `FederatedPair`
//! (the two sides' `p_input`/`p_target` `(B, S, C, H, W)` joined on the coil axis or relabelled)
//! and `RepetitionLayout` (complex `(B, S, C, H, W)` to the float layout `(B, 2C, H, W, S)` in the
//! plan's float). The private bool stamps they read (`combine`) come from each item's `meta`; the
//! items of one call must agree on them, since their outputs' keys depend on them.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::sample::repetition::{INPUT, TARGET, key};
use super::super::project::federated_pair::{FederatedPair, Layout};
use super::super::project::rep_layout::RepetitionLayout;
use super::copies::{Copy, canonical, kind, strides};
use super::heads::{Builder, shared_options};
use super::{Call, Plan, batch, build, has, input, meta};

/// The one value of bool stamp `k` every item carries (`None`: no item carries it).
fn shared_bool(call: &Call, k: &str, stage: &str) -> Result<Option<bool>> {
    let mut seen: Option<Option<bool>> = None;
    for i in 0..batch(call)? {
        let v = match meta(call, i, k) {
            None => None,
            Some(Meta::Bool(b)) => Some(*b),
            Some(_) => return Err(Error::Value(format!("{stage}: {k:?} must be a bool stamp"))),
        };
        if seen.is_some_and(|s| s != v) {
            return Err(Error::Unsupported(format!(
                "{stage}: the items of one device call must agree on {k:?}"
            )));
        }
        seen = Some(v);
    }
    Ok(seen.flatten())
}

fn shape4(call: &Call, k: &str) -> Result<[usize; 4]> {
    let t = input(call, k)?;
    match t.shape[..] {
        [_, s, c, h, w] => Ok([s, c, h, w]),
        _ => Err(Error::Value(format!(
            "FederatedPair: {k:?} must be (S, C, H, W), got {:?}",
            &t.shape[1..]
        ))),
    }
}

pub fn federated_pair(call: &Call) -> Result<Plan> {
    let st: FederatedPair = build(shared_options(call)?.clone())?;
    let (layout, [src, tgt], combine, split) = st.parts();
    let keys = [
        key(src, INPUT),
        key(src, TARGET),
        key(tgt, INPUT),
        key(tgt, TARGET),
    ];
    let mut b = Builder::new(call);
    if !keys.iter().any(|k| has(call, k)) {
        return Ok(b.finish());
    }
    let Some(layout) = layout else {
        return Err(Error::Value(
            "FederatedPair: a pair was served and no layout was given".into(),
        ));
    };
    let Some(combined) = shared_bool(call, combine, "FederatedPair")? else {
        return Err(Error::Value(format!(
            "FederatedPair: {combine:?} must be a bool stamp"
        )));
    };
    if !keys.iter().all(|k| has(call, k)) {
        return Err(Error::Value(format!(
            "FederatedPair: a pair needs all of {keys:?}"
        )));
    }
    let n = batch(call)?;
    let (ss, ts) = (shape4(call, &keys[0])?, shape4(call, &keys[2])?);
    let dt = input(call, &keys[0])?.dtype;
    if keys
        .iter()
        .any(|k| !input(call, k).is_ok_and(|t| t.dtype == dt))
    {
        return Err(Error::Type(
            "FederatedPair: the four keys must share one dtype".into(),
        ));
    }
    match layout {
        Layout::Stacked { per_contrast } => {
            if (ss[0], ss[2], ss[3]) != (ts[0], ts[2], ts[3]) {
                return Err(Error::Runtime(format!(
                    "Sizes of tensors must match except in dimension 1: the source k-space is \
                     {ss:?} and the target {ts:?} (S, C, H, W)"
                )));
            }
            for (name, (a, c)) in [("input", (0, 2)), ("target", (1, 3))] {
                let o = b.output(name, vec![n, ss[0], ss[1] + ts[1], ss[2], ss[3]], dt);
                b.plan.like.push(super::like(name, &keys[a], ""));
                b.place_on(&keys[a], o, 2, 0)?;
                b.place_on(&keys[c], o, 2, ss[1])?;
            }
            let channels = if combined { 2 } else { (ss[1] + ts[1]) as i64 };
            let start = if per_contrast { 1 } else { channels };
            b.ints("federated_target_channel_start", &vec![start; n]);
            if combined {
                b.ints(split, &vec![ss[1] as i64; n]);
            }
        }
        Layout::Separate | Layout::TargetOnly => {
            let mut moves = vec![("input", &keys[2]), ("target", &keys[3])];
            if layout == Layout::Separate {
                moves.push(("kspace_source", &keys[0]));
            }
            for (name, k) in moves {
                let t = input(call, k)?;
                let o = b.output(name, t.shape.clone(), dt);
                b.plan.like.push(super::like(name, k, ""));
                b.place(k, o, 0)?;
            }
        }
    }
    for k in &keys {
        b.drop_key(k);
    }
    Ok(b.finish())
}

pub fn repetition_layout(call: &Call) -> Result<Plan> {
    let st: RepetitionLayout = build(shared_options(call)?.clone())?;
    let (keys, combine, plan) = st.parts();
    let mut b = Builder::new(call);
    match shared_bool(call, combine, "RepetitionLayout")? {
        None => return Ok(b.finish()),
        Some(true) => {
            b.drop_key(combine);
            return Ok(b.finish());
        }
        Some(false) => b.drop_key(combine),
    }
    if !keys.iter().any(|k| has(call, k)) {
        return Err(Error::Value(format!(
            "RepetitionLayout: {combine:?} was served and none of {keys:?} is there to lay out"
        )));
    }
    for k in keys.iter().filter(|k| has(call, k)) {
        let (i, t) = b.read(k)?;
        let [n, s, c, h, w] = <[usize; 5]>::try_from(t.shape.as_slice()).map_err(|_| {
            Error::Value(format!(
                "RepetitionLayout: {k:?} must be (S, C, H, W), got {:?}",
                &t.shape[1..]
            ))
        })?;
        let real = match t.dtype {
            DType::C64 => DType::F32,
            DType::C128 => DType::F64,
            d => {
                return Err(Error::Value(format!(
                    "RepetitionLayout: {k:?} must be complex, got {}",
                    d.name()
                )));
            }
        };
        let to = plan.as_float(real)?;
        let o = b.output(k, vec![n, 2 * c, h, w, s], to);
        let (kd, _) = kind(real, to)?;
        let x = strides(&[n, s, c, h, w])
            .iter()
            .map(|v| 2 * v)
            .collect::<Vec<_>>();
        let d = strides(&[n, 2 * c, h, w, s]);
        let cp = Copy {
            src: i,
            dst: o,
            kind: kd,
            n: vec![n, s, c, h, w, 2],
            ss: vec![x[0], x[1], x[2], x[3], x[4], 1],
            ds: vec![d[0], d[4], 2 * d[1], d[2], d[3], d[1]],
            so: 0,
            dof: 0,
            tab: None,
        };
        canonical(&cp)?;
        b.copy_units(cp);
    }
    Ok(b.finish())
}
