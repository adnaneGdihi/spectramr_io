//! The data-movement stages of `transforms::project::layout` on the device, described from
//! shapes and options only: `SelectMiddleSlice` and `_EnsureMinimumSpatialSize` as gathers in
//! the `crop_pad` plan format, `SlabToChannel` as a permute, `ComplexToRealTransform` as a split
//! of each complex plane, `CoordinateGridTransform` as a grid written from host axis values.
//!
//! An image entry is an image (`is_image`) of the batch image's rank; the gathers hold one grid's
//! maps and refuse an image on another (`off_grid`).

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::math::axis::linspace_f32;
use super::super::super::kernels::math::pad::{PadMode, pad_maps};
use super::super::project::bookkeeping::ACQUIRED_EXTENT_KEY;
use super::super::project::layout::{
    ComplexToReal, CoordinateGrid, MinimumSpatialSize, SelectMiddleSlice, SlabToChannel,
};
use super::super::stage::StageSpec;
use super::{
    Call, Output, Plan, TensorDesc, batch, build, device_map, image_kind, image5, input, is_image,
    off_grid,
};

type Entry<'a> = &'a (String, TensorDesc);

/// The one built stage every item shares.
fn shared<S: StageSpec>(call: &Call, key: impl Fn(&S) -> String) -> Result<S> {
    let mut all = call.items.iter().map(|o| build::<S>(o.clone()));
    let f = all
        .next()
        .ok_or_else(|| Error::Value(format!("{}: no items", call.name)))??;
    for g in all {
        if key(&g?) != key(&f) {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share the stage's options",
                call.name
            )));
        }
    }
    Ok(f)
}

/// The batch's image entries, in batch order.
fn images<'a>(call: &'a Call) -> Result<Vec<Entry<'a>>> {
    let x = input(call, call.image)?;
    let kept = |(k, t): &&(String, TensorDesc)| {
        t.shape.len() == x.shape.len()
            && is_image(call, k)
            && (t.shape[2..] == x.shape[2..] || image_kind(call, 0, k).is_some())
    };
    Ok(call.inputs.iter().filter(kept).collect())
}

fn included<'a>(call: &'a Call, inc: &Option<Vec<String>>) -> Result<Vec<Entry<'a>>> {
    let inc = inc
        .as_ref()
        .ok_or_else(|| Error::Type("argument of type 'NoneType' is not iterable".into()))?;
    Ok(images(call)?
        .into_iter()
        .filter(|(k, _)| inc.contains(k))
        .collect())
}

/// A gather plan (`crop_pad` format) of every key by the per-axis maps shared by all items.
fn gather_plan(call: &Call, keys: &[Entry], maps: [Vec<i32>; 3]) -> Result<Plan> {
    let b = batch(call)?;
    let mut tables = Vec::new();
    for _ in 0..b {
        tables.extend(maps.iter().flatten().flat_map(|v| v.to_ne_bytes()));
    }
    tables.resize(tables.len().div_ceil(16) * 16 + 16 * b * keys.len(), 0);
    let o = [maps[0].len(), maps[1].len(), maps[2].len()];
    let mut plan = Plan {
        tables,
        ..Plan::default()
    };
    plan.params = vec![o[0] as f64, o[1] as f64, o[2] as f64, 0.0];
    for (k, t) in keys {
        let mut shape = t.shape.clone();
        let n = shape.len();
        shape[2..].copy_from_slice(&o[..n - 2]);
        plan.reads.push(k.clone());
        plan.outputs.push(Output {
            key: k.clone(),
            shape,
            dtype: t.dtype,
        });
    }
    Ok(plan)
}

fn ident(n: usize) -> Vec<i32> {
    (0..n as i32).collect()
}

fn middle(call: &Call) -> Result<Plan> {
    let s = shared::<SelectMiddleSlice>(call, |s| format!("{:?}", s.include))?;
    let keys = included(call, &s.include)?;
    keys.iter().try_for_each(|(k, t)| off_grid(call, k, t))?;
    let d = image5(call.name, call.image, input(call, call.image)?)?;
    gather_plan(
        call,
        &keys,
        [ident(d[2]), ident(d[3]), vec![(d[4] / 2) as i32]],
    )
}

fn minimum(call: &Call) -> Result<Plan> {
    let s = shared::<MinimumSpatialSize>(call, |s| format!("{:?}", s.min))?;
    let mut keys = images(call)?;
    let first = keys.first().map_or(call.image, |(k, _)| k.as_str());
    let d = image5(call.name, first, input(call, first)?)?;
    let cur = [d[2], d[3], d[4]];
    let pads = s.pads(cur);
    if pads == [(0, 0); 3] {
        let grid = input(call, first)?.shape[2..].to_vec();
        keys.retain(|(_, t)| t.shape[2..] == grid); // the host leaves every image as it is
    }
    keys.iter().try_for_each(|(k, t)| off_grid(call, k, t))?;
    let lead = pads.map(|p| p.0 as i64);
    let maps = pad_maps(&cur, &pads, PadMode::Constant)?;
    let Ok([m0, m1, m2]) = <[Vec<isize>; 3]>::try_from(maps) else {
        return Err(Error::Value(format!("{}: three axis maps", call.name)));
    };
    let maps = [device_map(&m0), device_map(&m1), device_map(&m2)];
    if d[4] == 1 && maps[2].len() != 1 && input(call, call.image)?.shape.len() == 4 {
        return Err(Error::Unsupported(format!(
            "{}: a 2-D batch padded along z is not a 2-D batch",
            call.name
        )));
    }
    let mut plan = gather_plan(call, &keys, maps)?;
    if let Some((k, t)) = call.inputs.iter().find(|(k, _)| k == ACQUIRED_EXTENT_KEY)
        && lead != [0; 3]
    {
        {
            if t.dtype != DType::I64 || t.shape.len() != 2 || t.shape[1] < 3 {
                return Err(Error::Type(format!(
                    "{k} must be int64 (B, >=3), got {t:?}"
                )));
            }
            plan.reads.push(k.clone());
            plan.outputs.push(Output {
                key: k.clone(),
                shape: t.shape.clone(),
                dtype: t.dtype,
            });
            plan.params.extend(lead.map(|v| v as f64));
        }
    }
    Ok(plan)
}

/// `SlabToChannel`: params per key, the depth folded into channels (1: a copy).
fn slab(call: &Call) -> Result<Plan> {
    let s = shared::<SlabToChannel>(call, |s| format!("{:?}{}", s.include, s.owner_axis))?;
    let mut plan = Plan::default();
    for (k, t) in included(call, &s.include)? {
        let [b, c, x, y, z] = image5(call.name, k, t)?;
        let fold = if [x, z][usize::from(!s.owner_axis)] > 1 {
            z
        } else {
            1
        };
        let shape = if fold == 1 {
            t.shape.clone()
        } else {
            vec![b, c * z, x, y, 1]
        };
        plan.reads.push(k.clone());
        plan.outputs.push(Output {
            key: k.clone(),
            shape,
            dtype: t.dtype,
        });
        plan.params.push(fold as f64);
    }
    Ok(plan)
}

/// `ComplexToRealTransform`: params per key `[plane, kind]` (0 complex64, 1 complex128, 2
/// complex128 narrowed to float32).
fn c2r(call: &Call) -> Result<Plan> {
    let s = shared::<ComplexToReal>(call, |s| {
        format!("{:?}{}{}", s.keys, s.interleave, s.narrow)
    })?;
    let mut plan = Plan::default();
    for (k, t) in call.inputs {
        if !s.keys.contains(k) || !matches!(t.shape.len(), 4 | 5) || !is_image(call, k) {
            continue;
        }
        let kind = match t.dtype {
            DType::C64 => 0.0,
            DType::C128 if s.interleave && s.narrow => 2.0,
            DType::C128 => 1.0,
            _ => continue,
        };
        let [_, c, x, y, z] = image5(call.name, k, t)?;
        let plane = if s.interleave {
            x * y * z
        } else {
            c * x * y * z
        };
        let mut shape = t.shape.clone();
        shape[1] *= 2;
        let dtype = if kind == 1.0 { DType::F64 } else { DType::F32 };
        plan.reads.push(k.clone());
        plan.outputs.push(Output {
            key: k.clone(),
            shape,
            dtype,
        });
        plan.params.extend([plane as f64, kind]);
    }
    Ok(plan)
}

/// `CoordinateGridTransform`: tables the three axes' values (float32), params `[X, Y, Z]`;
/// `coord_resolution` stays host meta, the list of tuples the host collate gives.
fn coords(call: &Call) -> Result<Plan> {
    let g = shared::<CoordinateGrid>(call, |g| format!("{}{}{}", g.enabled, g.normalize, g.batch))?;
    let Some((_, t)) = call
        .inputs
        .iter()
        .find(|(k, _)| k == "input")
        .filter(|_| g.enabled)
    else {
        return Ok(Plan::default());
    };
    let [b, _, x, y, z] = image5(call.name, "input", t)?;
    let axis = |n: usize| match (g.normalize, n) {
        (true, 1) => vec![0.0f32],
        (true, _) => linspace_f32(-1.0, 1.0, n),
        (false, _) => (0..n).map(|i| i as f32).collect(),
    };
    let tables = [x, y, z]
        .iter()
        .flat_map(|&n| axis(n))
        .flat_map(f32::to_ne_bytes)
        .collect();
    let mut shape = vec![b, 3, x, y, z];
    if g.batch {
        shape.insert(1, 1);
    }
    let res = Meta::Tuple([x, y, z].iter().map(|&n| Meta::Int(n as i64)).collect());
    Ok(Plan {
        outputs: vec![Output {
            key: "coords".into(),
            shape,
            dtype: DType::F32,
        }],
        host: vec![("coord_resolution".into(), vec![res; b])],
        tables,
        params: vec![x as f64, y as f64, z as f64],
        ..Plan::default()
    })
}

pub fn describe(call: &Call) -> Result<Plan> {
    match call.name {
        "SelectMiddleSlice" => middle(call),
        "_EnsureMinimumSpatialSize" => minimum(call),
        "SlabToChannel" => slab(call),
        "ComplexToRealTransform" => c2r(call),
        _ => coords(call),
    }
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: layout status {code}")
}
