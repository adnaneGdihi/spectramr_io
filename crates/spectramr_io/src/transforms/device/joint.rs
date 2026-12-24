//! `JointKSpaceImageRotation` on a batch (`transforms::project::joint_rotation`): each item's
//! element is the host's draw (its per-sample stream from the item's `file_id` and
//! `slice_index`), uploaded as float32 `cos`/`sin` of the angle and the roll's source offsets;
//! every included image is sampled on the device at the rotation grid (the host's `affine_grid`
//! axes uploaded, its products and grid-sample taps in its order), rolled, in float32 and
//! widened back for float64 and complex128 as the host. Bitwise.
//!
//! Params: per job `[code (0 f4, 1 f8, 2 c8, 3 c16), read, planes (B C), c, h, w, d, axes at]`.
//! Tables: per item `[cos, sin]` float32, then the shift `[dy, dx]` int32 (the roll reads
//! `(j - shift) mod n`, as `kernels::math::pad::roll_maps`), then each size's `bx`, `by`.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::degrade::warp::affine_base;
use super::super::super::sample::pyrepr;
use super::super::super::sample::subject::Entry;
use super::super::project::joint_rotation::{JointRotation, OP, refused};
use super::super::stage::StageCtx;
use super::heads::shared_options;
use super::{Call, Output, Plan, batch, build, is_image, meta};

pub const PARAMS: usize = 8;

pub fn describe(call: &Call) -> Result<Plan> {
    let st: JointRotation = build(shared_options(call)?.clone())?;
    let bn = batch(call)?;
    let mut els = Vec::with_capacity(bn);
    for b in 0..bn {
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
        let salt = st.salt();
        let stream = StageCtx::per_sample_stream_of_entries(
            (e("file_id").as_ref(), e("slice_index").as_ref()),
            OP,
            st.run_seed,
            salt.as_deref(),
            keys,
        )?;
        st.check_shift()?;
        els.push(st.drawn(&stream)?);
    }
    let mut p = Plan::default();
    let mut sizes: Vec<((usize, usize), usize)> = Vec::new();
    let mut axes = Vec::<u8>::new();
    let mut jobs = Vec::new();
    for (key, t) in call
        .inputs
        .iter()
        .filter(|(k, _)| st.include_keys.contains(k) && is_image(call, k))
    {
        if t.shape.iter().skip(1).product::<usize>() == 0 {
            continue;
        }
        let code = match t.dtype {
            DType::F32 => 0,
            DType::F64 => 1,
            DType::C64 => 2,
            DType::C128 => 3,
            dt => return Err(refused(dt)),
        };
        let &[_, c, h, w, d] = &t.shape[..] else {
            return Err(Error::Value(format!(
                "JointKSpaceImageRotation reads (C, H, W, D) images; {key:?} has shape {:?}",
                &t.shape[1..]
            )));
        };
        let at = match sizes.iter().find(|s| s.0 == (h, w)) {
            Some(s) => s.1,
            None => {
                let at = axes.len();
                axes.extend(
                    affine_base(w)
                        .into_iter()
                        .chain(affine_base(h))
                        .flat_map(|v| v.to_ne_bytes()),
                );
                sizes.push(((h, w), at));
                at
            }
        };
        jobs.push([code, p.reads.len(), bn * c, c, h, w, d, at]);
        p.reads.push(key.clone());
        p.outputs.push(Output {
            key: key.clone(),
            shape: t.shape.clone(),
            dtype: t.dtype,
        });
    }
    for el in &els {
        let a = el.angle as f32;
        p.tables
            .extend([a.cos(), a.sin()].iter().flat_map(|v| v.to_ne_bytes()));
    }
    for el in &els {
        p.tables.extend(
            [el.shift.0 as i32, el.shift.1 as i32]
                .iter()
                .flat_map(|v| v.to_ne_bytes()),
        );
    }
    let base = p.tables.len();
    p.tables.extend(axes);
    for mut j in jobs {
        j[7] += base;
        p.params.extend(j.map(|v| v as f64));
    }
    Ok(p)
}
