//! `CoilCombineTransform` on a batch (host: `project::combine`, the chain mount): each listed
//! coil k-space `(B, C, H, W[, D])` (complex, or interleaved real pairs) to its combined k-space as
//! float32 `[Re, Im]` channels, or the real `rss_image` groups. The centred FFTs run on cuFFT, so
//! the result is the host's within the tolerance in lanes/REPIN.md, not bitwise. The head mount
//! is `coil_head`'s program.
//! Params: `[method, groups, pairs_out_d, sense_maps_read]`, per read `[c, pairs, d_out]`.
//!
//! The batch carries no image meta, so a `block` complex layout on the SENSE maps (which the host
//! refuses) cannot be seen here; the maps are read as interleaved `[Re c0, Im c0, ..]`.

use super::super::super::coils::kspace::Pairing;
use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::combine::{Method, RealInput};
use super::super::project::combine_spec::CoilStage;
use super::{Call, Output, Plan, built_shared, has, image5, input, is_image};

pub const REASONS: super::Reasons = &[];

/// The chain options, `None` for the head mount.
type Chain = Option<(u8, Vec<String>, String, usize, bool, bool)>;

fn chain(s: &CoilStage) -> Chain {
    let CoilStage::Chain(c) = s else { return None };
    let m = match c.method {
        Method::Rss => 0,
        Method::RssImage => 1,
        Method::RssPerChannel => 2,
        Method::Sense => 3,
    };
    Some((
        m,
        c.keys.clone(),
        c.sensitivity_key.clone(),
        c.groups,
        c.real_input == RealInput::EvenChannelsArePairs,
        c.pairing == Pairing::SliceInterleave,
    ))
}

/// The coil count of `key` and whether it is interleaved real pairs; `None`: left unchanged.
fn coils(
    name: &str,
    t: &super::TensorDesc,
    ch: usize,
    pairs_ok: bool,
) -> Result<Option<(usize, bool)>> {
    Ok(match t.dtype {
        DType::C64 | DType::C128 => Some((ch, false)),
        _ if ch == 1 || ch == 2 => None,
        DType::F32 | DType::F64 if pairs_ok && ch.is_multiple_of(2) => Some((ch / 2, true)),
        _ => {
            return Err(Error::Value(format!(
                "[CoilCombine] {name} is real with {ch} channels — odd channel count is genuinely \
                 ambiguous (multi-contrast vs interleaved coils). Either (a) pass complex tensors, \
                 (b) cast to 1-channel magnitude before this transform, or (c) unmount \
                 CoilCombineTransform when coil_processing_mode != 'multi_coil'."
            )));
        }
    })
}

pub fn describe(call: &Call) -> Result<Plan> {
    let Some((method, keys, sens, groups, pairs_ok, interleave)) = built_shared(call, chain)?
    else {
        let h = built_shared(call, super::coil_head::head)?;
        return super::coil_head::describe(call, h.expect("a stage that is not a chain is a head"));
    };
    let mut plan = Plan::default();
    let mut per = Vec::new();
    for (name, t) in call.inputs {
        if !keys.contains(name) || !matches!(t.shape.len(), 4 | 5) || !is_image(call, name) {
            continue;
        }
        let [_, ch, _, w, d] = image5(call.name, name, t)?;
        let Some((c, pairs)) = coils(name, t, ch, pairs_ok)? else {
            continue;
        };
        let mut shape = t.shape.clone();
        let mut d_out = d;
        match method {
            0 if interleave && d.is_multiple_of(2) => {
                if w == 2 {
                    return Err(Error::Unsupported(
                        "rss with the owner's pairing on W = 2 (read as a trailing re/im pair)"
                            .into(),
                    ));
                }
                d_out = d / 2;
                shape[1] = 2;
            }
            1 => {
                if groups == 0 || !c.is_multiple_of(groups) {
                    return Err(Error::Value(format!(
                        "[CoilCombine] {c} coils do not split into channel_groups={groups} equal \
                         groups."
                    )));
                }
                shape[1] = groups;
            }
            _ => shape[1] = 2,
        }
        if shape.len() == 5 {
            shape[4] = d_out;
        }
        plan.reads.push(name.clone());
        plan.outputs.push(Output {
            key: name.clone(),
            shape,
            dtype: DType::F32,
        });
        per.extend([c as f64, f64::from(u8::from(pairs)), d_out as f64]);
    }
    let mut maps = -1.0;
    if method == 3 && !plan.reads.is_empty() {
        if !has(call, &sens) {
            return Err(Error::Value(format!(
                "[CoilCombine] method='sense' requires sensitivity maps but none were found under \
                 '{sens}' in the subject. Either supply sensitivity maps or choose \
                 method='rss'/'rss_image'. (CLAUDE.md pitfall #9)"
            )));
        }
        let m = input(call, &sens)?;
        let md = image5(call.name, &sens, m)?;
        for (j, r) in plan.reads.iter().enumerate() {
            let x = image5(call.name, r, input(call, r)?)?;
            let c = per[3 * j] as usize;
            if !m.dtype.is_complex() && md[1] != 2 * c {
                return Err(Error::Value(format!(
                    "[CoilCombine] method='sense' needs complex sensitivity maps; got real maps \
                     with {} channels for {c} coils under '{sens}'. Provide complex ESPIRiT maps \
                     under that key, or 2*coils interleaved real channels [Re c0, Im c0, ...].",
                    md[1]
                )));
            }
            let mc = if m.dtype.is_complex() {
                md[1]
            } else {
                md[1] / 2
            };
            let real_ok = matches!(m.dtype, DType::C64 | DType::C128 | DType::F32 | DType::F64);
            if !real_ok || mc * md[2] * md[3] * md[4] != c * x[2] * x[3] * x[4] || md[2..] != x[2..]
            {
                return Err(Error::Value(format!(
                    "[CoilCombine] sense maps of {} values for coil images of {}",
                    mc * md[2] * md[3] * md[4],
                    c * x[2] * x[3] * x[4]
                )));
            }
        }
        maps = plan.reads.len() as f64;
        plan.reads.push(sens);
    }
    plan.params = vec![f64::from(method), groups as f64, 0.0, maps];
    plan.params.extend(per);
    Ok(plan)
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: CoilCombineTransform status {code}")
}
