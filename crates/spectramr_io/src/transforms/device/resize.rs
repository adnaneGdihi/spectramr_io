//! `Resize` on the device (`stage::resample::Resize`): each item's `Resample` onto the spacing
//! that takes the subject's shape to the target (`transforms::device::resample::plan_of`), then,
//! when the resampled shape misses the target, the host's warning and its zero-filled centred
//! `CropOrPad` as one gather per image from a resampled copy in the workspace, with the affines
//! moved as that `CropOrPad` moves them.
//!
//! Tables and params: `plan_of`'s, then for a fix-up the gather's per-item `x + y + z` int32
//! maps and `16 B` zero fill bytes, then `[maps, fill, x, y, z]` after the per-image params.

use super::super::super::core::error::{Error, Result};
use super::super::super::kernels::math::crop_or_pad::Plan as Placement;
use super::super::super::sample::geometry::shift;
use super::super::super::sample::subject::consistent_values;
use super::super::stage::crop_pad::NOT_ONE_SPACE;
use super::super::stage::resample::{Onto, Resample, Resize, resize_miss};
use super::super::warp::Target;
use super::resample::{RS_PARAMS, keep_unchanged_affines, plan_of, shared};
use super::{Call, Plan, space};

/// One axis's gather map: the centred zero pad of `n` to `t`, sliced by the centred crop.
fn axis(n: usize, t: usize) -> Vec<i32> {
    let (pad, crop) = (t.saturating_sub(n), n.saturating_sub(t));
    (0..t)
        .map(|i| {
            let s = i as i64 + crop.div_ceil(2) as i64 - pad.div_ceil(2) as i64;
            if (0..n as i64).contains(&s) {
                s as i32
            } else {
                -1
            }
        })
        .collect()
}

pub fn describe(call: &Call) -> Result<Plan> {
    let s: Resize = shared(call)?;
    let b = call.items.len();
    let mut spacings = Vec::with_capacity(b);
    let mut si = None;
    for k in 0..b {
        space::shape_and_spacing(call, k)?;
        let first = space::images(call, k)?.into_iter().next();
        let (_, shape, a) = first.ok_or_else(|| {
            Error::Unsupported(format!("{}: the batch carries no image dict", call.name))
        })?;
        let sp = super::super::super::sample::geometry::spacing(&a);
        let so = so_of(&s, shape);
        spacings.push([0, 1, 2].map(|a| shape[a] as f64 / so[a] as f64 * sp[a]));
        si = Some(shape);
    }
    let si = si.unwrap_or_default();
    let so = so_of(&s, si);
    let rs = Resample {
        onto: Onto::Fixed(Target::Spacing([1.0; 3])),
        skip: None,
        image_interp: s.image_interp.clone(),
        label_interp: s.label_interp.clone(),
        scalars_only: false,
        antialias: false,
        select: s.select.clone(),
    };
    let mut plan = plan_of(call, &rs, &|k| Ok(Target::Spacing(spacings[k])))?;
    let n = plan.reads.len();
    let now = |j: usize| [3, 4, 5].map(|i| plan.params[RS_PARAMS * j + i] as usize);
    // The host reads `spatial_shape` over every image after the resample.
    let shapes = |k: usize| -> Result<Vec<(String, Vec<f64>)>> {
        Ok(space::images(call, k)?
            .into_iter()
            .map(|(key, sh, _)| {
                let j = plan.reads.iter().position(|r| r == key);
                let v = j.map_or(sh, now);
                (key.to_owned(), v.iter().map(|&d| d as f64).collect())
            })
            .collect())
    };
    let shape_check = |k: usize| -> Result<()> {
        let v = shapes(k)?;
        let refs: Vec<(&str, Vec<f64>)> = v.iter().map(|(a, x)| (a.as_str(), x.clone())).collect();
        consistent_values("spatial_shape", &refs)
    };
    (0..b).try_for_each(shape_check)?;
    let got = if n > 0 { now(0) } else { si };
    if got != so {
        plan.warnings = vec![resize_miss(got, so); b];
        fix_up(call, &mut plan, (got, so))?;
    }
    keep_unchanged_affines(call, &mut plan)?;
    Ok(plan)
}

fn so_of(s: &Resize, si: [usize; 3]) -> [usize; 3] {
    [0, 1, 2].map(|a| {
        if s.target[a] == -1 {
            si[a]
        } else {
            s.target[a] as usize
        }
    })
}

/// The host's `CropOrPad(so)` after the resample: consistent affines, the moved affines over
/// `plan_of`'s, the gather maps, the outputs reshaped.
fn fix_up(call: &Call, plan: &mut Plan, (now, so): ([usize; 3], [usize; 3])) -> Result<()> {
    let (b, n) = (call.items.len(), plan.reads.len());
    let place = Placement::centred(now, so, false, false)?;
    let lo = |p: Option<[(usize, usize); 3]>, sign: i64| p.map(|q| q.map(|(v, _)| sign * v as i64));
    let moves = [lo(place.padding, -1), lo(place.cropping, 1)];
    for k in 0..b {
        let affs: Vec<(&str, Vec<f64>)> = space::images(call, k)?
            .into_iter()
            .map(
                |(key, _, a)| match plan.reads.iter().position(|r| r == key) {
                    Some(j) => (key, read_affine(plan, j, k)),
                    None => (key, a.iter().flatten().copied().collect()),
                },
            )
            .collect();
        if consistent_values("affine", &affs).is_err() {
            return Err(Error::Runtime(NOT_ONE_SPACE.into()));
        }
    }
    for j in 0..n {
        for k in 0..b {
            let v = read_affine(plan, j, k);
            let mut a = [[0.0; 4]; 4];
            for (i, x) in v.iter().enumerate() {
                a[i / 4][i % 4] = *x;
            }
            for m in moves.iter().flatten() {
                a = shift(&a, *m);
            }
            let at = plan.params[RS_PARAMS * j + 1] as usize + 128 * k;
            let bytes: Vec<u8> = a.iter().flatten().flat_map(|x| x.to_ne_bytes()).collect();
            plan.tables[at..at + 128].copy_from_slice(&bytes);
        }
    }
    plan.tables.resize(plan.tables.len().div_ceil(16) * 16, 0);
    let maps = plan.tables.len();
    let one: Vec<i32> = (0..3).flat_map(|a| axis(now[a], so[a])).collect();
    for _ in 0..b {
        plan.tables.extend(one.iter().flat_map(|v| v.to_ne_bytes()));
    }
    plan.tables.resize(plan.tables.len().div_ceil(16) * 16, 0);
    let fill = plan.tables.len();
    plan.tables.resize(fill + 16 * b, 0);
    let p = [maps, fill, so[0], so[1], so[2]];
    plan.params.extend(p.map(|v| v as f64));
    for o in plan
        .outputs
        .iter_mut()
        .filter(|o| !o.key.ends_with(".affine"))
    {
        let d = o.shape.len() - 2;
        o.shape[2..].copy_from_slice(&so[..d]);
    }
    Ok(())
}

fn read_affine(plan: &Plan, j: usize, k: usize) -> Vec<f64> {
    let at = plan.params[RS_PARAMS * j + 1] as usize + 128 * k;
    plan.tables[at..at + 128]
        .chunks(8)
        .map(|c| f64::from_ne_bytes(c.try_into().unwrap_or_default()))
        .collect()
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    format!("{}: Resize status {code}", m.file_id)
}
