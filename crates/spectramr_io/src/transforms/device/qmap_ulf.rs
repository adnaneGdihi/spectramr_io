//! `SimulateULFFromQMaps` on the device: per render, the Ernst signal of the `(PD, T1, T2)` maps
//! (float32, the host's `working`), one batched cuFFT forward on the `(X, Y)` planes, the thermal
//! normals of the item's per-sample stream (device draws at the host's counters) and the EMI
//! tones (weights from the host's uniforms, `degrade::tone_weight`), one inverse, and `|.|` into
//! a new image with the identity affine. Shifts are folded into the gathers. The T1 median check
//! is a device selection over each item's positive T1 (`runtime/select.cu`) and a status.
//!
//! Tables: float32 `[ernst x renders (6 each), tones (J Y complex), weights (renders x B Z C X J
//! complex)]`, padded to 8 bytes, then the identity affine (16 float64) and the items' stream
//! seeds (uint64). Params: `[renders, J, (sigma, noise) per render, float count]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::degrade::{Ernst, tone_table, tone_weight};
use super::super::super::sample::pyrepr;
use super::super::project::qmap_ulf::{CLASS, NAME, QmapUlf, T_READ, T1_MS};
use super::super::stage::StageCtx;
use super::{Call, Output, Plan, build, image5, input, like, meta};

/// Status: the T1 median lies outside the operator's millisecond range.
pub const UNITS: i32 = 1;

pub const REASONS: super::Reasons = &[(
    UNITS,
    UNITS,
    "expects the T1 map in milliseconds; its median (aux 0) is outside [20.0, 20000.0]",
)];

/// The text without the item's options: the T1 key is unknown here, the median is in `aux[0]`.
pub fn message(code: i32, aux: [f64; 2], file_id: &str) -> String {
    units(code, aux, file_id, "t1_map")
}

/// The host's text, byte for byte: the item's `t1_map` key and the median from `aux[0]`.
pub fn detail(code: i32, aux: [f64; 2], file_id: &str, opts: &[(String, Meta)]) -> String {
    match build::<QmapUlf>(opts.to_vec()) {
        Ok(st) => units(code, aux, file_id, &st.maps[1]),
        Err(_) => message(code, aux, file_id),
    }
}

fn units(code: i32, aux: [f64; 2], file_id: &str, key: &str) -> String {
    if code != UNITS {
        return format!("{file_id}: {CLASS} status {code}");
    }
    format!(
        "{file_id}: {CLASS} expects '{key}' in milliseconds; its median is {}, outside [{}, {}]. \
         A median below 10 means seconds (multiply by 1000); a median at or below 1 means the \
         maps were normalized -- set quantitative.units to 'physical', because the operator's \
         exponentials are not scale-free and a normalized map renders a plausible but wrong \
         image.",
        pyrepr::general(aux[0], 4),
        pyrepr::float(T1_MS.0),
        pyrepr::float(T1_MS.1)
    )
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st = build::<QmapUlf>(call.items[0].clone())?;
    if st.maxwell {
        return Err(Error::Value(format!(
            "{CLASS} on the plane serves enable_maxwell only where the operator's concomitant \
             phase is exactly 0 (gz = 0, no slice offset); this one is not"
        )));
    }
    let missing: Vec<&String> = st.maps.iter().filter(|k| !super::has(call, k)).collect();
    if !missing.is_empty() {
        let [r, t1, t2] = &st.maps;
        let keys: Vec<&str> = call.inputs.iter().map(|(k, _)| k.as_str()).collect();
        return Err(Error::Value(format!(
            "{CLASS} renders from quantitative maps and the subject is missing {missing:?}. It \
             requires '{r}', '{t1}' and '{t2}' -- which dataset_type: quantitative emits by name. \
             Available keys: {keys:?}."
        )));
    }
    let x = input(call, &st.maps[1])?;
    let [b, c, h, w, z] = image5(CLASS, &st.maps[1], x)?;
    for m in &st.maps {
        let t = input(call, m)?;
        if t.shape != x.shape {
            return Err(Error::Value(format!(
                "{CLASS} on the plane needs the three maps in one shape; '{m}' is {:?}, '{}' {:?}",
                &t.shape[1..],
                st.maps[1],
                &x.shape[1..]
            )));
        }
        if t.dtype.is_complex() {
            return Err(Error::Type(format!(
                "{CLASS} is defined on real data and got torch.{}; take the magnitude or split \
                 real and imaginary parts first",
                t.dtype.name()
            )));
        }
        if matches!(t.dtype, DType::F16 | DType::BF16) {
            return Err(Error::Type(format!(
                "{CLASS} computes in float32 or float64 and got torch.{}, a held precision. A \
                 loader chain lifts held data at its entry; called on its own, lift it first.",
                t.dtype.name()
            )));
        }
        if t.dtype != x.dtype || !matches!(t.dtype, DType::F32 | DType::F64) {
            return Err(Error::Unsupported(format!(
                "{CLASS} on the device takes float32 or float64 maps of one dtype, not {}",
                t.dtype.name()
            )));
        }
    }
    let mut renders = vec![st.b0_target];
    if st.render_target {
        renders.push(st.b0_source);
    }
    let noise = st.enable_noise;
    let j = if noise && st.enable_emi {
        st.emi.len()
    } else {
        0
    };
    let mut tab: Vec<f32> = Vec::new();
    for &b0 in &renders {
        let ratio = b0 as f32 / st.b0_source as f32;
        let e = Ernst::new(ratio, st.beta, st.gamma_t2, st.tr, st.te, st.alpha);
        tab.extend([e.r1, e.r2, e.sin_a, e.cos_a, e.ntr, e.nte]);
    }
    let pos: Vec<f32> = st.emi.iter().map(|&(f, _)| f as f32 * T_READ).collect();
    let amp: Vec<f32> = st.emi.iter().map(|&(_, a)| a as f32).collect();
    let mut tone = Vec::new();
    tone_table(&pos[..j], w, &mut tone);
    tab.extend(tone.iter().flat_map(|v| [v.re, v.im]));
    let nu = z * (h + c) * j;
    let mut seeds = Vec::with_capacity(b);
    let mut weights: Vec<f32> = Vec::new();
    for k in 0..b {
        let s = StageCtx::per_sample_stream_of(
            meta(call, k, "file_id"),
            meta(call, k, "slice_index"),
            NAME,
            st.run_seed,
            None,
        )?;
        seeds.push(s.seed());
        if j == 0 {
            continue;
        }
        for r in 0..renders.len() {
            let mut u = vec![0f32; nu];
            s.fill_uniform_f32((r * nu) as u64, &mut u)?;
            let per = (h + c) * j;
            for p in 0..z * c {
                let ur = &u[(p / c) * per..(p / c + 1) * per];
                for ky in 0..h {
                    for t in 0..j {
                        let v = tone_weight(ur, (h, j), p % c, (ky, t), &amp[..j]);
                        weights.extend([v.re, v.im]);
                    }
                }
            }
        }
    }
    // Weights are stored render-major: reorder from item-major.
    let per_render = z * c * h * j * 2;
    let mut wt = Vec::with_capacity(weights.len());
    for r in 0..renders.len() {
        for k in 0..b {
            let at = (k * renders.len() + r) * per_render;
            wt.extend_from_slice(weights.get(at..at + per_render).unwrap_or(&[]));
        }
    }
    tab.extend(wt);
    let floats = tab.len();
    let mut tables: Vec<u8> = tab.iter().flat_map(|v| v.to_ne_bytes()).collect();
    while !tables.len().is_multiple_of(8) {
        tables.push(0);
    }
    let eye: [f64; 16] = std::array::from_fn(|i| f64::from(u8::from(i % 5 == 0)));
    tables.extend(eye.iter().flat_map(|v| v.to_ne_bytes()));
    tables.extend(seeds.iter().flat_map(|v| v.to_ne_bytes()));
    let mut params = vec![renders.len() as f64, j as f64];
    for &b0 in &renders {
        let sigma = if noise {
            (st.thermal_scale / b0.powf(1.75)) as f32
        } else {
            0.0
        };
        params.extend([f64::from(sigma), f64::from(u8::from(noise))]);
    }
    params.push(floats as f64);
    let mut keys = vec![st.output_image.clone()];
    if st.render_target {
        keys.push(st.target_image.clone());
    }
    let mut outputs = Vec::new();
    let mut likes = Vec::new();
    for key in &keys {
        outputs.push(Output {
            key: key.clone(),
            shape: vec![b, c, h, w, z],
            dtype: DType::F32,
        });
        likes.push(like(key, &st.maps[1], "intensity"));
    }
    for key in &keys {
        outputs.push(Output {
            key: format!("{key}.affine"),
            shape: vec![b, 4, 4],
            dtype: DType::F64,
        });
    }
    Ok(Plan {
        reads: st.maps.to_vec(),
        outputs,
        tables,
        status: true,
        params,
        like: likes,
        ..Plan::default()
    })
}
