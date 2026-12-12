//! `SyntheticMarkerTransform` on a batch (`transforms::project::marker`): `marker` like `input`,
//! `amplitude * peak * plane`. The centres are the host's own draws, from each item's `file_id`
//! and `slice_index` (or the fixed `seed`), uploaded as float32 uniforms; the peak is a device
//! max of `|input|` per item (a NaN wins, clamped below at float32's `tiny`), the plane the
//! float32 max of the dots. `exp` is float64 rounded once against the host's float32 `exp`, the
//! complex magnitude CUDA's: at most an ulp or two apart.
//!
//! Params: `[markers, den (float32 2 sigma^2), amplitude, input code (0 f4, 1 f8, 2 c8, 3 c16),
//! per-item values, h, w, d]`; tables: the uniforms, `2 markers` per item.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::rng::{DrawId, Item};
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Entry;
use super::super::project::marker::SyntheticMarker;
use super::super::stage::StageCtx;
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, has, input, meta};

const OP: &str = "SyntheticMarkerTransform";

pub fn describe(call: &Call) -> Result<Plan> {
    let st: SyntheticMarker = build(shared_options(call)?.clone())?;
    if !has(call, "input") {
        return Err(Error::Key(
            "synthetic_marker needs subject['input'] to size the marker".into(),
        ));
    }
    let bn = batch(call)?;
    let mut tables = Vec::with_capacity(8 * st.num_markers * bn);
    for b in 0..bn {
        let stream = match st.seed {
            Some(v) => DrawId::Marker.stream(Item::Int(i128::from(v)))?,
            None => {
                let e = |k: &str| meta(call, b, k).map(|m| Entry::Meta(m.clone()));
                let keys = || {
                    let mut k: Vec<&str> = call.meta[b].iter().map(|(n, _)| n.as_str()).collect();
                    k.extend(
                        call.inputs
                            .iter()
                            .map(|(n, _)| n.as_str())
                            .filter(|n| !n.contains('.')),
                    );
                    k.sort_unstable();
                    pyrepr::list(&k)
                };
                StageCtx::per_sample_stream_of_entries(
                    (e("file_id").as_ref(), e("slice_index").as_ref()),
                    "synthetic_marker",
                    st.run_seed,
                    None,
                    keys,
                )?
            }
        };
        let mut u = vec![0f32; 2 * st.num_markers];
        stream.fill_uniform_f32(0, &mut u)?;
        tables.extend(u.iter().flat_map(|v| v.to_ne_bytes()));
    }
    let t = input(call, "input")?;
    let (code, real) = match t.dtype {
        DType::F32 => (0, DType::F32),
        DType::F64 => (1, DType::F64),
        DType::C64 => (2, DType::F32),
        DType::C128 => (3, DType::F64),
        dt => {
            return Err(Error::Type(format!(
                "synthetic_marker on the plane sizes its dots from a float or complex input, not torch.{}",
                dt.name()
            )));
        }
    };
    let &[_, c, h, w, d] = &t.shape[..] else {
        return Err(Error::Value(format!(
            "{OP}: input is (C, H, W, D), got {:?}",
            &t.shape[1..]
        )));
    };
    let den = f64::from((2.0 * st.sigma_px.powi(2)) as f32);
    Ok(Plan {
        reads: vec!["input".into()],
        outputs: vec![Output {
            key: "marker".into(),
            shape: t.shape.clone(),
            dtype: real,
        }],
        like: vec![("marker".into(), "input".into(), String::new())],
        tables,
        params: vec![
            st.num_markers as f64,
            den,
            st.amplitude,
            f64::from(code),
            (c * h * w * d) as f64,
            h as f64,
            w as f64,
            d as f64,
        ],
        ..Plan::default()
    })
}
