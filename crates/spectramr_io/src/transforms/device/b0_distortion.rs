//! `RandomB0Distortion` on the device: each item's smooth field is the host's
//! (`project::b0_distortion::field` on the item's stage stream, `seeds`), planned here from host
//! values and uploaded as a table; each selected image `(B, C, W, H, D)` (float32 or complex64,
//! labels too) is pulled back along W through the host's 3-D trilinear rule (`border`,
//! `align_corners=True`, the taps' float32 products and sum in torch's corner order), one thread
//! per output voxel. Bitwise with the host.
//!
//! Tables (float32): the items' fields `(H, W)`, `linspace(-1, 1, W)`, `linspace(-1, 1, H)`, then
//! each key's `linspace(-1, 1, D)`. Params: `[w, h, md]` then per key the offset of its z table.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::rng::Stream;
use super::super::project::b0_distortion::{B0Distortion, field, small};
use super::super::project::intensity_aug::torch_int_name;
use super::super::stage::Select;
use super::{Call, Plan, build, built_shared, image5, meta, same_as};

const OP: &str = "RandomB0Distortion";

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: {OP} status {code}")
}

fn selected(s: &Select, key: &str) -> bool {
    let has = |l: &Option<Vec<String>>| l.as_ref().map(|v| v.iter().any(|x| x == key));
    has(&s.include) != Some(false) && has(&s.exclude) != Some(true)
}

/// The selected images in batch order: the keys the collate gave an affine.
pub(crate) fn images<'a>(call: &'a Call, s: &Select) -> Vec<&'a str> {
    (call.inputs.iter())
        .map(|(k, _)| k.as_str())
        .filter(|k| meta(call, 0, &format!("{k}.affine")).is_some() && selected(s, k))
        .collect()
}

pub fn describe(call: &Call) -> Result<Plan> {
    built_shared::<B0Distortion, _>(call, |s| {
        let sel = (s.select.include.clone(), s.select.exclude.clone());
        (s.max_displacement.to_bits(), sel)
    })?;
    let st = build::<B0Distortion>(call.items[0].clone())?;
    let names = images(call, &st.select);
    let Some(first) = names.first() else {
        return Ok(Plan::default());
    };
    let x0 = super::input(call, first)?;
    let [b, _, w, h, _] = image5(OP, first, x0)?;
    let seeds = call.seeds.filter(|s| s.len() >= b).ok_or_else(|| {
        Error::Value(format!(
            "{OP}: the device field needs the items' stream keys (seeds)"
        ))
    })?;
    let mut tab: Vec<f32> = Vec::with_capacity(b * h * w + w + h);
    for &seed in &seeds[..b] {
        let st_ = Stream::from_owner_seed(seed);
        let mut noise = vec![0f32; small(h) * small(w)];
        st_.fill_normal_f32(0, &mut noise)?;
        let mut u = [0f32; 1];
        st_.fill_uniform_f32(noise.len() as u64, &mut u)?;
        tab.extend(field(&noise, u[0], st.max_displacement, [h, w], 1)?);
    }
    tab.extend(linspace_f32(-1.0, 1.0, w));
    tab.extend(linspace_f32(-1.0, 1.0, h));
    let mut params = vec![w as f64, h as f64];
    let mut outputs = Vec::new();
    for name in &names {
        let x = super::input(call, name)?;
        let [_, _, wi, hi, d] = image5(OP, name, x)?;
        if (wi, hi) != (w, h) {
            return Err(Error::Value(format!(
                "{OP} on the plane warps images sharing the first image's (W, H) = ({w}, {h}); \
                 {name:?} has shape {:?}",
                &x.shape[1..]
            )));
        }
        match x.dtype {
            DType::F32 | DType::C64 => {}
            d => {
                return Err(
                    match torch_int_name(d)
                        .filter(|_| matches!(d, DType::I8 | DType::I16 | DType::I32 | DType::I64))
                    {
                        Some(n) => Error::Unsupported(format!(
                            "\"grid_sampler3d_cpu\" not implemented for '{n}'"
                        )),
                        None => Error::Type(format!(
                            "{OP} on the plane warps float32 or complex64 images (torch's float32 \
                         grid_sample), not torch.{} ({name:?})",
                            d.name()
                        )),
                    },
                );
            }
        }
        params.push(tab.len() as f64);
        tab.extend(linspace_f32(-1.0, 1.0, d));
        outputs.push(same_as(name, x));
    }
    Ok(Plan {
        reads: names.iter().map(|s| s.to_string()).collect(),
        outputs,
        tables: tab.iter().flat_map(|v| v.to_ne_bytes()).collect(),
        params,
        ..Plan::default()
    })
}
