//! The head mount's `phase_reference_rss` on a batch (host: `project::coil_head_phase_ref`): keys
//! `(B, N, C, H, W)` complex k-space, combined per block of the reference's `S` slices onto the
//! reference coil of each slice (per cut of the coils at the item's split stamp), as `(B, cuts * 2
//! * N / S, H, W, S)` real channels held to the plan's float dtype. With `phase_encode_axis` the
//! reference's acquired-line support is written as a new label image. FFT steps: the
//! CoilCombine tolerance; the reference coils, the support and the layout are exact.
//! Params: `[HEAD_PR, t64, c, h, w, s, split, pe_last]`, per key `[self, n, s, x64, c, h, w]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::precision::PrecisionPlan;
use super::super::super::sample::subject::Meta;
use super::super::project::coil_head_phase_ref::{PhaseRef, SUPPORT};
use super::coil_head::held;
use super::{Call, Output, Plan, batch, has, image5, input, like, meta};

/// The program marker in `params[0]`.
pub const HEAD_PR: f64 = 101.0;

fn split(call: &Call, key: Option<&String>, c: usize) -> Result<(usize, Vec<String>)> {
    let Some(key) =
        key.filter(|k| (0..batch(call).unwrap_or(0)).any(|i| meta(call, i, k).is_some()))
    else {
        return Ok((0, Vec::new()));
    };
    let mut out = None;
    for i in 0..batch(call)? {
        let n = match meta(call, i, key) {
            Some(Meta::Int(n)) => usize::try_from(*n)
                .map_err(|_| Error::Value(format!("phase_reference_rss: {key:?} is {n}")))?,
            _ => {
                return Err(Error::Value(format!(
                    "phase_reference_rss: {key:?} must be an int stamp"
                )));
            }
        };
        if out.is_some_and(|o| o != n) {
            return Err(Error::Unsupported(format!(
                "phase_reference_rss: the items of one device call carry different {key:?} splits"
            )));
        }
        out = Some(n);
    }
    let n = out.unwrap_or(0);
    if n == 0 || n >= c {
        return Err(Error::Value(format!(
            "phase_reference_rss: split {n} is not inside the reference's {c} coils"
        )));
    }
    Ok((n, vec![key.clone()]))
}

pub fn describe(call: &Call, keys: &[String], p: &PhaseRef, plan: &PrecisionPlan) -> Result<Plan> {
    let b = batch(call)?;
    let rt = input(call, &p.reference)?;
    let own = keys.iter().map(|k| (k, false));
    let all: Vec<(&String, bool)> = own
        .chain(p.self_referenced.iter().map(|k| (k, true)))
        .filter(|(k, _)| has(call, k))
        .collect();
    if !rt.dtype.is_complex() {
        return match all
            .iter()
            .find(|(k, _)| input(call, k).is_ok_and(|t| t.dtype.is_complex()))
        {
            Some((k, _)) => Err(Error::Value(format!(
                "phase_reference_rss: {k:?} is complex k-space but the reference {:?} is already \
                 combined",
                p.reference
            ))),
            None => Ok(Plan::default()),
        };
    }
    let t64 = match rt.dtype {
        DType::C64 => false,
        DType::C128 => true,
        d => {
            return Err(Error::Unsupported(format!(
                "phase_reference_rss of {}",
                d.name()
            )));
        }
    };
    let tr = if t64 { DType::F64 } else { DType::F32 };
    let x = held(plan, tr)?;
    let [_, s, c, h, w] = image5(call.name, &p.reference, rt)?;
    let (cut, drops) = split(call, p.split_key.as_ref(), c)?;
    let mut out = Plan {
        reads: vec![p.reference.clone()],
        drops,
        params: vec![
            HEAD_PR,
            f64::from(u8::from(t64)),
            c as f64,
            h as f64,
            w as f64,
            s as f64,
            cut as f64,
            p.pe_last.map_or(-1.0, |l| f64::from(u8::from(l))),
        ],
        ..Plan::default()
    };
    if p.pe_last.is_some() {
        out.outputs.push(Output {
            key: SUPPORT.into(),
            shape: vec![b, 1, h, w, s],
            dtype: DType::U8,
        });
        out.outputs.push(Output {
            key: format!("{SUPPORT}.affine"),
            shape: vec![b, 4, 4],
            dtype: DType::F64,
        });
        out.like.push(like(SUPPORT, &p.reference, "label"));
    }
    for (key, own_ref) in all {
        let t = input(call, key)?;
        if t.shape.len() != 5 || t.dtype != rt.dtype {
            return Err(Error::Value(format!(
                "phase_reference_rss: {key:?} is {} {:?}; the reference is {} (S, C, H, W)",
                t.dtype.name(),
                &t.shape[1..],
                rt.dtype.name()
            )));
        }
        let [_, n, kc, kh, kw] = image5(call.name, key, t)?;
        let (bs, cuts) = if own_ref {
            (n, 1)
        } else {
            (s, if cut > 0 { 2 } else { 1 })
        };
        if !own_ref && ([kc, kh, kw] != [c, h, w] || !n.is_multiple_of(s)) {
            return Err(Error::Value(format!(
                "phase_reference_rss: {:?} is not whole blocks of the reference's {:?}",
                &t.shape[1..],
                [s, c, h, w]
            )));
        }
        out.reads.push(key.clone());
        out.outputs.push(Output {
            key: key.clone(),
            shape: vec![b, cuts * 2 * (n / bs), kh, kw, bs],
            dtype: x,
        });
        out.params.extend([
            f64::from(u8::from(own_ref)),
            n as f64,
            bs as f64,
            f64::from(u8::from(x == DType::F64)),
            kc as f64,
            kh as f64,
            kw as f64,
        ]);
    }
    Ok(out)
}
