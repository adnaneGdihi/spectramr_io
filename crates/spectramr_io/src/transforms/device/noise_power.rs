//! `AcquiredNoisePower` on a batch (host: `project::noise_power`): reads each complex k-space
//! key `(B, C, H, W, 1)` (or `(B, C, H, W)`), writes the float32 stamp `into` as `(B, K)`, one
//! column per key, the host's `(K,)` stamp stacked by the collate. The k-space keys are left as
//! they are. The host's domain check (k-space, not image) has no device counterpart: a batch
//! tensor carries no domain. No data check, so no status.
//! Params: `[K]` then `C` of each key, in `reads` order.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::project::noise_power::AcquiredNoisePower;
use super::{Call, Output, Plan, batch, built_shared, has, image5, input};

pub const REASONS: super::Reasons = &[];

pub fn describe(call: &Call) -> Result<Plan> {
    let keys = built_shared(call, |s: &AcquiredNoisePower| s.keys.clone())?;
    let into = built_shared(call, |s: &AcquiredNoisePower| s.into.clone())?;
    if has(call, &into) {
        return Err(Error::Value(format!(
            "AcquiredNoisePower: the item already holds {into:?}"
        )));
    }
    let b = batch(call)?;
    let mut params = vec![keys.len() as f64];
    for key in &keys {
        let x = input(call, key)?;
        let d = image5(call.name, key, x)?;
        let five_ok = x.shape.len() == 4 || x.shape[4] == 1;
        if !matches!(x.dtype, DType::C64 | DType::C128) || !five_ok {
            return Err(Error::Value(format!(
                "AcquiredNoisePower: {key:?} must be complex k-space (C, H, W, 1), got {} {:?} \
                 in KSpace",
                x.dtype.name(),
                &x.shape[1..]
            )));
        }
        params.push(d[1] as f64);
    }
    Ok(Plan {
        reads: keys,
        outputs: vec![Output {
            key: into,
            shape: vec![b, params[0] as usize],
            dtype: DType::F32,
        }],
        params,
        ..Plan::default()
    })
}

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: AcquiredNoisePower status {code}")
}
