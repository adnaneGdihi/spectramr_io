//! `NoiseGateTransform` (`project::noise_gate`): per item and key, the k-th smallest `|x|` (an
//! exact radix select on its order key) and the gate `|x| > floor`. Integer images are lifted to
//! float32 first, as the host does; complex and held-precision images raise the host's errors.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::noise_gate::NoiseGate;
use super::{Call, Output, Plan, batch, built_shared, is_image};

/// The 0-based rank of the host's floor among `n` magnitudes.
pub fn rank(p: f64, n: usize) -> usize {
    let k = ((p / 100.0 * n as f64) as i64).clamp(1, (n as i64 - 1).max(1)) as usize;
    k.min(n) - 1
}

pub fn describe(call: &Call) -> Result<Plan> {
    let (keys, percentile, mask_value) = built_shared(call, |s: &NoiseGate| {
        (
            s.keys.clone(),
            s.percentile.to_bits(),
            s.mask_value.to_bits(),
        )
    })?;
    let (percentile, mask_value) = (f64::from_bits(percentile), f64::from_bits(mask_value));
    let _ = batch(call)?;
    let mut plan = Plan::default();
    for key in &keys {
        let Some((_, t)) = call
            .inputs
            .iter()
            .find(|(n, _)| n == key && is_image(call, n))
        else {
            if key == "target" {
                continue;
            }
            return Err(Error::Key(format!(
                "NoiseGateTransform gates '{key}', which the subject lacks."
            )));
        };
        let op = format!("NoiseGateTransform[{key}]");
        let out = match t.dtype {
            DType::F32 | DType::F64 => t.dtype,
            d if d.is_complex() => {
                return Err(Error::Type(format!(
                    "{op} is defined on real data and got torch.{}; take the magnitude or split \
                     real and imaginary parts first",
                    d.name()
                )));
            }
            d @ (DType::F16 | DType::BF16) => {
                return Err(Error::Type(format!(
                    "{op} computes in float32 or float64 and got torch.{}, a held precision. A \
                     loader chain lifts held data at its entry; called on its own, lift it first.",
                    d.name()
                )));
            }
            DType::U8
            | DType::I8
            | DType::I16
            | DType::U16
            | DType::I32
            | DType::U32
            | DType::I64
            | DType::U64 => DType::F32,
            d => {
                return Err(Error::Type(format!(
                    "{op} on the plane gates real images, not torch.{}",
                    d.name()
                )));
            }
        };
        let n: usize = t.shape[1..].iter().product();
        plan.reads.push(key.clone());
        plan.outputs.push(Output {
            key: key.clone(),
            shape: t.shape.clone(),
            dtype: out,
        });
        plan.params.push(if n == 0 {
            0.0
        } else {
            rank(percentile, n) as f64
        });
    }
    plan.params.push(mask_value);
    Ok(plan)
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: NoiseGateTransform status {code}")
}
