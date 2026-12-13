//! `RetrospectiveImageUndersampling` (`project::undersample`) on a device batch: `image_key`
//! `(B, C, H, W, D)`, float32 or float64, replaced by `|ifft2c(mask * fft2c(x))|` through cuFFT
//! in complex64 / complex128. The `(h, w)` mask is the host's fixed per-shape draw
//! (`ImageUndersampling::mask` without a replay), built here and uploaded as a table. A replayed
//! owner mask is a host-path input (`draw_scope` replays); the device batch carries none.
//!
//! Table: the `h w` mask bytes. Params: `[h, w, d, planes, double]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::masks::generator::generate;
use super::super::super::rng::Stream;
use super::super::super::sample::pyrepr;
use super::super::project::undersample::{ImageUndersampling, MASK_SEED};
use super::{Call, Output, Plan, built_shared, has, input};

pub fn describe(call: &Call) -> Result<Plan> {
    let (r, cf, kind, key) = built_shared(call, |s: &ImageUndersampling| {
        (
            s.acceleration.to_bits(),
            s.center_fraction.to_bits(),
            s.mask_type.clone(),
            s.image_key.clone(),
        )
    })?;
    if !has(call, &key) {
        let mut keys: Vec<String> = call.inputs.iter().map(|(k, _)| k.clone()).collect();
        keys.sort();
        return Err(Error::Key(format!(
            "RetrospectiveImageUndersampling: subject has no '{key}' key to undersample (keys: {})",
            pyrepr::list(&keys)
        )));
    }
    let (r, cf) = (f64::from_bits(r), f64::from_bits(cf));
    if r == 1.0 {
        return Ok(Plan::default());
    }
    let t = input(call, &key)?;
    let double = match t.dtype {
        DType::F32 => false,
        DType::F64 => true,
        d => {
            return Err(Error::Type(format!(
                "RetrospectiveImageUndersampling on the plane reads a float32 or float64 \
                 magnitude image, not {}",
                d.name()
            )));
        }
    };
    if t.shape.len() != 5 {
        return Err(Error::Value(format!(
            "RetrospectiveImageUndersampling reads (B, C, H, W, D) images, not {:?}",
            t.shape
        )));
    }
    let (h, w, d) = (t.shape[2], t.shape[3], t.shape[4]);
    let mask = generate(&kind, h, w, r, cf, &Stream::from_owner_seed(MASK_SEED))?;
    Ok(Plan {
        reads: vec![key.clone()],
        outputs: vec![Output {
            key,
            shape: t.shape.clone(),
            dtype: t.dtype,
        }],
        tables: mask,
        params: vec![
            h as f64,
            w as f64,
            d as f64,
            (t.shape[0] * t.shape[1]) as f64,
            f64::from(u8::from(double)),
        ],
        ..Plan::default()
    })
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: RetrospectiveImageUndersampling status {code}")
}
