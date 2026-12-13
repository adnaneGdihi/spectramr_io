//! `PhysicsSynchronization` and `ScoutAcquisitionTransform` on a batch: centred 2-D transforms over
//! `(H, W)` of `(B, C, H, W, D)` images through one cuFFT plan per call.
//!
//! - Sync: `kspace_key` = `fft2c(source)` as `(B, 2C, H, W, D)` reals `[Re c0, Im c0, ..]`, a new
//!   image like the source (its affine, kind `intensity`).
//! - Scout, k-space: the key zeroed outside the centred `scout_resolution` window, bitwise in any
//!   dtype. Image: `ifft2c(window(fft2c(x)))`, complex. Each output is `scout` (one key) or
//!   `scout_<key>`, a copy of its key's image.
//!
//! The transforms match the host to FFT rounding, not bitwise (cuFFT against the host's FFT).
//! Params, per job: `[mode (0 sync, 1 k-space window, 2 image window), read, out, code, complex128,
//! planes (B C), h, w, d, x0, y0, sx, sy, itemsize]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::pyrepr;
use super::super::project::scout::ScoutAcquisition;
use super::super::project::sync::PhysicsSynchronization;
use super::heads::shared_options;
use super::{Call, Output, Plan, build, has, input};

pub const PARAMS: usize = 14;

/// The kernel source code of a dtype the sync reads, and whether it computes in complex128.
fn sync_code(dt: DType) -> Option<(u8, bool)> {
    Some(match dt {
        DType::C64 => (0, false),
        DType::C128 => (1, true),
        DType::F32 => (2, false),
        DType::F64 => (3, true),
        DType::U8 => (4, false),
        DType::I16 => (5, false),
        DType::U16 => (6, false),
        DType::I32 => (7, false),
        _ => return None,
    })
}

fn dims(call: &Call, name: &str, k: &str) -> Result<[usize; 5]> {
    match input(call, k)?.shape[..] {
        [b, c, h, w, d] => Ok([b, c, h, w, d]),
        ref s => Err(Error::Value(format!(
            "{name}: {k:?} is (C, H, W, D), got {:?}",
            &s[1..]
        ))),
    }
}

fn job(
    mode: u8,
    (read, out): (usize, usize),
    (code, wide): (u8, bool),
    [b, c, h, w, d]: [usize; 5],
) -> Vec<f64> {
    let mut v = vec![
        f64::from(mode),
        read as f64,
        out as f64,
        f64::from(code),
        f64::from(u8::from(wide)),
    ];
    v.extend([b * c, h, w, d].map(|x| x as f64));
    v
}

pub fn sync(call: &Call) -> Result<Plan> {
    let st: PhysicsSynchronization = build(shared_options(call)?.clone())?;
    if !has(call, &st.source_key) {
        let mut names: Vec<String> = call
            .inputs
            .iter()
            .filter(|(k, _)| !k.contains('.'))
            .map(|(k, _)| k.clone())
            .collect();
        names.sort();
        return Err(Error::Key(format!(
            "PhysicsSynchronization: source key '{}' is not in the subject (images: {}).",
            st.source_key,
            pyrepr::list(&names)
        )));
    }
    let t = input(call, &st.source_key)?;
    let (code, wide) = sync_code(t.dtype).ok_or_else(|| {
        Error::Type(format!(
            "PhysicsSynchronization computes in float32 or float64 and got torch.{}, a held \
             precision. A loader chain lifts held data at its entry; called on its own, lift it first.",
            t.dtype.name()
        ))
    })?;
    let s = dims(call, "PhysicsSynchronization", &st.source_key)?;
    let real = if wide { DType::F64 } else { DType::F32 };
    let mut params = job(0, (0, 0), (code, wide), s);
    params.extend([0.0; 5]);
    Ok(Plan {
        reads: vec![st.source_key.clone()],
        outputs: vec![Output {
            key: st.kspace_key.clone(),
            shape: vec![s[0], 2 * s[1], s[2], s[3], s[4]],
            dtype: real,
        }],
        like: vec![(
            st.kspace_key.clone(),
            st.source_key.clone(),
            "intensity".into(),
        )],
        params,
        ..Plan::default()
    })
}

pub fn scout(call: &Call) -> Result<Plan> {
    let st: ScoutAcquisition = build(shared_options(call)?.clone())?;
    let (sx, sy) = st.resolution;
    let mut plan = Plan::default();
    for key in st.keys.iter().filter(|k| has(call, k)) {
        let t = input(call, key)?;
        let s = dims(call, "ScoutAcquisitionTransform", key)?;
        if sx > s[2] || sy > s[3] {
            return Err(Error::Value(format!(
                "scout_resolution {} larger than input spatial dims ({}, {})",
                pyrepr::tuple(&[sx as f64, sy as f64], true),
                s[2],
                s[3]
            )));
        }
        let (mode, code, dt) = match (st.image_domain, t.dtype) {
            (false, d) => (1, (0, false), d),
            (true, DType::C64) => (2, (0, false), DType::C64),
            (true, DType::C128) => (2, (1, true), DType::C128),
            (true, DType::F32) => (2, (2, false), DType::C64),
            (true, DType::F64) => (2, (3, true), DType::C128),
            (true, d) => {
                return Err(Error::Type(format!(
                    "ScoutAcquisitionTransform promotes float32 or float64 to complex, not {}",
                    d.name()
                )));
            }
        };
        let name = if st.keys.len() == 1 {
            "scout".to_string()
        } else {
            format!("scout_{key}")
        };
        let read = plan.reads.len();
        plan.reads.push(key.clone());
        plan.outputs.push(Output {
            key: name.clone(),
            shape: t.shape.clone(),
            dtype: dt,
        });
        plan.like.push((name, key.clone(), String::new()));
        let mut v = job(mode, (read, plan.outputs.len() - 1), code, s);
        v.extend([(s[2] - sx) / 2, (s[3] - sy) / 2, sx, sy, t.dtype.size()].map(|x| x as f64));
        plan.params.extend(v);
    }
    Ok(plan)
}
