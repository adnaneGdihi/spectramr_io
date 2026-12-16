//! `MetaTaskUndersample` on a batch (`transforms::project::meta_task`): `task_target` a copy of
//! the source, `task_input` `|ifft2c(mask fft2c(x))|` under the host's own mask (its seeded
//! permutation, built on the host from the shape alone and uploaded), or a copy without an
//! acceleration. Both are new images like the source. The transforms match the host to FFT
//! rounding. Params: `[masked, complex128, planes (B C), h, w, d]`; tables: the `(H, W)` mask.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::pyrepr;
use super::super::project::meta_task::{INPUT_KEY, MetaTaskUndersample, SOURCE_KEYS, TARGET_KEY};
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, has, input, meta};

pub fn describe(call: &Call) -> Result<Plan> {
    let st: MetaTaskUndersample = build(shared_options(call)?.clone())?;
    let bn = batch(call)?;
    for key in [INPUT_KEY, TARGET_KEY] {
        if has(call, key) || (0..bn).any(|b| meta(call, b, key).is_some()) {
            return Err(Error::Key(format!(
                "MetaTaskUndersample: the subject already holds '{key}'"
            )));
        }
    }
    let Some(key) = SOURCE_KEYS.iter().find(|k| has(call, k)) else {
        let mut keys: Vec<String> = call
            .inputs
            .iter()
            .filter(|(k, _)| !k.contains('.'))
            .map(|(k, _)| k.clone())
            .collect();
        keys.extend(
            call.meta
                .first()
                .into_iter()
                .flatten()
                .map(|(k, _)| k.clone()),
        );
        keys.sort();
        keys.dedup();
        return Err(Error::Key(format!(
            "MetaTaskUndersample: the subject has none of {} (keys: {})",
            pyrepr::list(&SOURCE_KEYS),
            pyrepr::list(&keys)
        )));
    };
    let t = input(call, key)?;
    let &[_, c, h, w, d] = &t.shape[..] else {
        return Err(Error::Value(format!(
            "MetaTaskUndersample: {key:?} is (C, H, W, D), got {:?}",
            &t.shape[1..]
        )));
    };
    if h == 0 || w == 0 {
        return Err(Error::Value(format!(
            "MetaTaskUndersample needs a non-empty (H, W) plane, got {:?}",
            &t.shape[1..]
        )));
    }
    if !matches!(t.dtype, DType::F32 | DType::F64) {
        return Err(Error::Type(format!(
            "MetaTaskUndersample on the plane reads a float32 or float64 image, not {}",
            t.dtype.name()
        )));
    }
    let mask = st.task_mask(h, w)?;
    let out = |k: &str| Output {
        key: k.into(),
        shape: t.shape.clone(),
        dtype: t.dtype,
    };
    let wide = f64::from(u8::from(t.dtype == DType::F64));
    Ok(Plan {
        reads: vec![(*key).to_owned()],
        outputs: vec![out(INPUT_KEY), out(TARGET_KEY)],
        like: [INPUT_KEY, TARGET_KEY]
            .map(|k| (k.to_owned(), (*key).to_owned(), "intensity".to_owned()))
            .to_vec(),
        params: vec![
            f64::from(u8::from(mask.is_some())),
            wide,
            (bn * c) as f64,
            h as f64,
            w as f64,
            d as f64,
        ],
        tables: mask.unwrap_or_default(),
        ..Plan::default()
    })
}
