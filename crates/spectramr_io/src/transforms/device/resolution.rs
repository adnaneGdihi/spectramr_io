//! `ResolutionDegradation` on the device: each item's fraction (and thickness) index is the host's
//! draw from the item's `file_id`/`slice_index` stream (`StageCtx::per_sample_stream_of`, planned
//! here from host values); each key's `(B, C, H, W, D)` image is low-passed through cuFFT to the
//! item's centred `(round(H f), round(W f))` window (the host's `fft2c` pair, so a tolerance), a
//! full window passing the item through unchanged (bitwise); with thicknesses, the item's
//! `SliceProfileTransform(decimate=False)` then blurs along `D` (the device slice-profile kernel,
//! bitwise on its input). `resolution_degradation_record` is stamped per item.
//!
//! Tables: per item the `K` float64 taps, per item `(sym, 1, 1)`, then per key and item
//! `(kh, kw, pass)`, all int32. Params: `[keys, K, thick]`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Meta;
use super::super::project::resolution::{ResolutionDegradation, STAMP_KEY};
use super::super::stage::StageCtx;
use super::slice_profile::item;
use super::{Call, Plan, build, built_shared, has, input, meta, same_as};

const OP: &str = "ResolutionDegradation";

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {OP} status {code}")
}

fn shared(call: &Call) -> Result<ResolutionDegradation> {
    built_shared::<ResolutionDegradation, _>(call, |s| {
        let f: Vec<u64> = s.fractions.iter().map(|v| v.to_bits()).collect();
        let t: Vec<u64> = s.thicknesses.iter().map(|v| v.to_bits()).collect();
        let p = s.profiles.first().map(|p| p.profile);
        (f, t, p, s.keys.clone(), s.run_seed)
    })?;
    build::<ResolutionDegradation>(call.items[0].clone())
}

/// Item `k`'s fraction and thickness indices, the host's draw.
fn draw(call: &Call, st: &ResolutionDegradation, k: usize) -> Result<(usize, Option<usize>)> {
    let fid = meta(call, k, "file_id");
    let s = StageCtx::per_sample_stream_of(
        fid,
        meta(call, k, "slice_index"),
        "resolution_degradation",
        st.run_seed,
        None,
    )?;
    let mut f = [0u64; 1];
    s.fill_below(st.fractions.len() as u64, 0, &mut f)?;
    let t = match st.thicknesses.len() {
        0 => None,
        n => {
            let mut t = [0u64; 1];
            s.fill_below(n as u64, 1, &mut t)?;
            Some(t[0] as usize)
        }
    };
    Ok((f[0] as usize, t))
}

fn missing(call: &Call, key: &str) -> Error {
    let mut keys: Vec<String> = call.inputs.iter().map(|(k, _)| k.clone()).collect();
    keys.extend(
        call.items
            .first()
            .into_iter()
            .flatten()
            .map(|(k, _)| k.clone()),
    );
    keys.retain(|k| !k.contains('.'));
    keys.sort();
    keys.dedup();
    let keys: Vec<String> = keys.iter().map(|k| pyrepr::string(k)).collect();
    Error::Value(format!(
        "resolution_degradation: subject has no {}; it has [{}].",
        pyrepr::string(key),
        keys.join(", ")
    ))
}

pub fn describe(call: &Call) -> Result<Plan> {
    let st = shared(call)?;
    let b = call.items.len();
    let (mut taps, mut flags, mut wins, mut stamps) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut outputs = Vec::new();
    let draws: Vec<_> = (0..b).map(|k| draw(call, &st, k)).collect::<Result<_>>()?;
    for key in &st.keys {
        if !has(call, key) {
            return Err(missing(call, key));
        }
        let x = input(call, key)?;
        let [_, _, h, w, _] = super::image5(OP, key, x)?;
        if !matches!(x.dtype, DType::F32 | DType::F64 | DType::C64 | DType::C128) {
            return Err(Error::Type(format!(
                "{OP} on the plane low-passes float32, float64 or complex images, not torch.{} ({})",
                x.dtype.name(),
                pyrepr::string(key)
            )));
        }
        for &(fi, _) in &draws {
            let f = *st
                .fractions
                .get(fi)
                .ok_or_else(|| Error::Value(format!("no fraction {fi}")))?;
            let side = |n: usize| ((n as f64 * f).round_ties_even() as usize).max(1);
            let (kh, kw) = (side(h), side(w));
            if (kh, kw) != (h, w) && (kh > h || kw > w) {
                return Err(Error::Value(format!(
                    "cannot keep a ({kh}, {kw}) block of a ({h}, {w}) k-space."
                )));
            }
            wins.extend([kh as i32, kw as i32, i32::from((kh, kw) == (h, w))]);
        }
        outputs.push(same_as(key, x));
    }
    let thick = !st.thicknesses.is_empty();
    for (k, &(fi, ti)) in draws.iter().enumerate() {
        let thickness = match ti {
            Some(i) => {
                let p = st
                    .profiles
                    .get(i)
                    .ok_or_else(|| Error::Value(format!("no thickness {i}")))?;
                let mut first: Option<(Vec<f64>, [i32; 3])> = None;
                for key in &st.keys {
                    let x = input(call, key)?;
                    if x.dtype.is_complex() {
                        return Err(Error::Type(format!(
                            "SliceProfileTransform on the plane blurs float32 or float64 images, \
                             not torch.{} (the owner drops a complex image's imaginary part and \
                             truncates integers)",
                            x.dtype.name()
                        )));
                    }
                    let got = item(call, p, key, k, super::image5(OP, key, x)?[4])?;
                    match &first {
                        None => first = Some(got),
                        Some(f) if *f != got => {
                            return Err(Error::Unsupported(format!(
                                "{OP}: the keys of one device item must share the z spacing"
                            )));
                        }
                        _ => {}
                    }
                }
                if let Some((w, f)) = first {
                    taps.extend(w);
                    flags.extend([f[0], 1, 1]);
                }
                pyrepr::float(st.thicknesses[i])
            }
            None => "None".into(),
        };
        let f = st.fractions[fi];
        stamps.push(Meta::Str(format!(
            "fraction={};slice_thickness_mm={thickness}",
            pyrepr::general(f, 6)
        )));
    }
    let kl = if thick { taps.len() / b.max(1) } else { 0 };
    let mut tables: Vec<u8> = taps.iter().flat_map(|v| v.to_ne_bytes()).collect();
    tables.extend(flags.iter().chain(&wins).flat_map(|v| v.to_ne_bytes()));
    Ok(Plan {
        reads: st.keys.clone(),
        outputs,
        tables,
        params: vec![st.keys.len() as f64, kl as f64, f64::from(u8::from(thick))],
        host: vec![(STAMP_KEY.into(), stamps)],
        ..Plan::default()
    })
}
