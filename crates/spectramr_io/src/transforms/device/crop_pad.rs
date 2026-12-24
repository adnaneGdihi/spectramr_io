//! `Crop`, `Pad` and `CropOrPad` on the device: each item becomes one gather through per-axis
//! source maps (the host's `pad_map` sliced by the crop), so a pad-then-crop is one copy. Every
//! image (`is_image`) on the batch's spatial grid is read and rewritten, as the host stage rewrites
//! every selected image; the maps and fills depend on shapes, options and stream keys only.
//!
//! Tables: per item `ox + oy + oz` int32 source indices (negative: fill), then per key and item
//! 16 bytes of fill, then per key whose items carry a host affine `B` moved affines (16 float64
//! each), written to `<key>.affine` in key order. Params: `[ox, oy, oz, stat, 0, affines
//! offset]`, `stat` 1/2 for a maximum/minimum fill taken on the device as the host takes it.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::math::pad::{PadMode, pad_map};
use super::super::super::rng::Stream;
use super::super::super::sample::geometry::shift;
use super::super::fill::fill_bytes;
use super::super::stage::Select;
use super::super::stage::crop_pad::{
    Crop, CropOrPad, NOT_ONE_SPACE, Pad, PadSpec, Six, placement, six,
};
use super::{
    Call, Output, Plan, build, device_map, host_affine, image_kind, image5, input, is_image, meta,
    off_grid,
};

/// One item's placement: padding, cropping (both host `Six`s), the pad spec, and the origin
/// moves the host applies to each affine in order (`Pad`'s `-pad`, then `Crop`'s `+crop`).
struct Place {
    pad: Six,
    crop: Six,
    mode: PadSpec,
    select: Select,
    moves: [Option<[i64; 3]>; 2],
}

fn lo(b: Six, sign: i64) -> [i64; 3] {
    [b[0], b[2], b[4]].map(|v| sign * v as i64)
}

fn seed(call: &Call, k: usize) -> Result<Stream> {
    let s = call.seeds.and_then(|s| s.get(k)).ok_or_else(|| {
        Error::Value(format!(
            "{}: a random location needs the items' stream keys",
            call.name
        ))
    })?;
    Ok(Stream::from_owner_seed(*s))
}

/// Item `k`'s spacing from its `spacing` entry, needed only for a target in mm or cm.
fn spacing(call: &Call, k: usize, units: &str) -> Result<[f64; 3]> {
    if units == "voxels" {
        return Ok([1.0; 3]);
    }
    let num = |m: &Meta| match m {
        Meta::Float(v) => Some(*v),
        Meta::Int(v) => Some(*v as f64),
        _ => None,
    };
    match meta(call, k, "spacing") {
        Some(Meta::List(l) | Meta::Tuple(l)) if l.len() == 3 => {
            let v: Vec<f64> = l.iter().filter_map(num).collect();
            (v.len() == 3)
                .then(|| [v[0], v[1], v[2]])
                .ok_or_else(|| Error::Value("CropOrPad: spacing must hold three numbers".into()))
        }
        _ => Err(Error::Unsupported(format!(
            "CropOrPad: a target in {units} needs each item's spacing as meta 'spacing'; the \
             device batch carries no affine"
        ))),
    }
}

fn place(call: &Call, k: usize, src: [usize; 3]) -> Result<Place> {
    let o = call.items[k].clone();
    Ok(match call.name {
        "Crop" => {
            let c = build::<Crop>(o)?;
            let mode = PadSpec::Number(0.0);
            Place {
                pad: [0; 6],
                crop: c.bounds,
                mode,
                select: c.select,
                moves: [None, Some(lo(c.bounds, 1))],
            }
        }
        "Pad" => {
            let p = build::<Pad>(o)?;
            Place {
                pad: p.bounds,
                crop: [0; 6],
                mode: p.mode,
                select: p.select,
                moves: [Some(lo(p.bounds, -1)), None],
            }
        }
        _ => {
            let c = build::<CropOrPad>(o)?;
            let (pad, crop) = match c.fixed {
                Some(f) => f,
                None => {
                    let st = if c.random { Some(seed(call, k)?) } else { None };
                    let sp = spacing(call, k, &c.units)?;
                    let (oc, op) = (c.only_crop, c.only_pad);
                    let p = placement(src, c.target, &c.units, sp, oc, op, st.as_ref())?;
                    (p.padding.map(six), p.cropping.map(six))
                }
            };
            let pad = pad.filter(|_| !c.only_crop);
            let crop = crop.filter(|_| !c.only_pad);
            Place {
                moves: [pad.map(|b| lo(b, -1)), crop.map(|b| lo(b, 1))],
                pad: pad.unwrap_or([0; 6]),
                crop: crop.unwrap_or([0; 6]),
                mode: c.pad.mode,
                select: c.pad.select,
            }
        }
    })
}

/// Axis `a`'s source map: the pad map of `n` sliced by the crop.
fn axis(n: usize, p: &Place, mode: PadMode, a: usize) -> Result<Vec<i32>> {
    let m = pad_map(n, p.pad[2 * a], p.pad[2 * a + 1], mode, a)?;
    let (b, e) = (p.crop[2 * a], p.crop[2 * a + 1]);
    if b + e > m.len() {
        return Err(Error::Value(format!(
            "{}: crop {:?} exceeds the padded axis {a} of {}",
            "CropOrPad",
            p.crop,
            m.len()
        )));
    }
    Ok(device_map(&m[b..m.len() - e]))
}

pub fn describe(call: &Call) -> Result<Plan> {
    let x = input(call, call.image)?;
    let d = image5(call.name, call.image, x)?;
    if call.name == "CropOrPad"
        && (0..d[0]).any(|k| super::space::affine_and_shape(call, k).is_err())
    {
        return Err(Error::Runtime(NOT_ONE_SPACE.into()));
    }
    let src = [d[2], d[3], d[4]];
    let places: Vec<Place> = (0..d[0])
        .map(|k| place(call, k, src))
        .collect::<Result<_>>()?;
    let pads = places.iter().any(|p| p.moves[0].is_some());
    let resolved = |p: &Place| {
        // A fill no voxel takes is not computed.
        (if pads {
            p.mode.resolve()
        } else {
            Ok((PadMode::Constant, 0.0))
        })
        .and_then(|m| match m.0 {
            PadMode::Mean | PadMode::Median => Err(Error::Unsupported(format!(
                "{}: a {:?} fill has no device body",
                call.name, m.0
            ))),
            _ => Ok(m),
        })
    };
    let (mode, value) = resolved(&places[0])?;
    let keys: Vec<&(String, super::TensorDesc)> = call
        .inputs
        .iter()
        .filter(|(k, t)| {
            let grid = t.shape.len() == x.shape.len() && t.shape[2..] == x.shape[2..];
            (grid || image_kind(call, 0, k).is_some())
                && is_image(call, k)
                && places[0].select.has(k)
        })
        .collect();
    keys.iter().try_for_each(|(k, t)| off_grid(call, k, t))?;
    let mut maps: Vec<i32> = Vec::new();
    let mut out: Option<[usize; 3]> = None;
    for p in &places {
        if p.select != places[0].select {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share include/exclude",
                call.name
            )));
        }
        if resolved(p)? != (mode, value) {
            return Err(Error::Unsupported(format!(
                "{}: the items of one device call must share the padding mode",
                call.name
            )));
        }
        let ax: Vec<Vec<i32>> = (0..3)
            .map(|a| axis(src[a], p, mode, a))
            .collect::<Result<_>>()?;
        let o = [ax[0].len(), ax[1].len(), ax[2].len()];
        if out.is_some_and(|f| f != o) {
            return Err(Error::Unsupported(format!(
                "{}: items reach spatial shapes {:?} and {o:?}; one device batch has one shape",
                call.name,
                out.unwrap_or_default()
            )));
        }
        out = Some(o);
        maps.extend(ax.into_iter().flatten());
    }
    let o = out.unwrap_or(src);
    if x.shape.len() == 4 && o[2] != 1 {
        return Err(Error::Unsupported(format!(
            "{}: a 2-D batch padded along z to {} is not a 2-D batch",
            call.name, o[2]
        )));
    }
    let stat = match mode {
        PadMode::Maximum => 1.0,
        PadMode::Minimum => 2.0,
        _ => 0.0,
    };
    let mut tables: Vec<u8> = maps.iter().flat_map(|v| v.to_ne_bytes()).collect();
    tables.resize(tables.len().div_ceil(16) * 16, 0);
    let mut outputs = Vec::new();
    for (k, t) in &keys {
        if stat != 0.0 && stat_tag(t.dtype).is_none() {
            // The host's own refusal (complex), else this backend's.
            fill_bytes(
                t.dtype,
                t.dtype.size(),
                mode,
                value,
                &vec![0; t.dtype.size()],
            )?;
            return Err(Error::Unsupported(format!(
                "{}: a {mode:?} fill of {k} ({:?}) has no device body",
                call.name, t.dtype
            )));
        }
        let n = t.dtype.size();
        if !matches!(n, 1 | 2 | 4 | 8 | 16) {
            return Err(Error::Unsupported(format!(
                "{}: {k} of {:?} has no device gather",
                call.name, t.dtype
            )));
        }
        let mut f = if stat == 0.0 {
            fill_bytes(t.dtype, n, mode, value, &[])?
        } else {
            vec![0; n]
        };
        f.resize(16, 0);
        for _ in 0..d[0] {
            tables.extend_from_slice(&f);
        }
        let mut shape = t.shape.clone();
        shape[2..].copy_from_slice(&o[..t.shape.len() - 2]);
        outputs.push(Output {
            key: k.clone(),
            shape,
            dtype: t.dtype,
        });
    }
    let at = tables.len();
    for (k, _) in &keys {
        if let Some(a) = moved(call, k, &places)? {
            tables.extend(a.iter().flat_map(|v| v.to_ne_bytes()));
            outputs.push(Output {
                key: format!("{k}.affine"),
                shape: vec![d[0], 4, 4],
                dtype: DType::F64,
            });
        }
    }
    Ok(Plan {
        warnings: Vec::new(),
        host: Vec::new(),
        drops: Vec::new(),
        like: Vec::new(),
        reads: keys.iter().map(|(k, _)| k.clone()).collect(),
        outputs,
        tables,
        status: false,
        params: vec![o[0] as f64, o[1] as f64, o[2] as f64, stat, 0.0, at as f64],
    })
}

/// Every item's affine of `key` moved as the host moves it, when the batch carries them.
fn moved(call: &Call, key: &str, places: &[Place]) -> Result<Option<Vec<f64>>> {
    let given: Vec<_> = (0..places.len())
        .map(|k| host_affine(call, k, key))
        .collect::<Result<_>>()?;
    if given.iter().all(Option::is_none) {
        return Ok(None);
    }
    let mut out = Vec::with_capacity(16 * places.len());
    for (a, p) in given.into_iter().zip(places) {
        let mut a = a.ok_or_else(|| {
            Error::Value(format!(
                "{}: {key} carries an affine on some items only",
                call.name
            ))
        })?;
        for v in p.moves.iter().flatten() {
            a = shift(&a, *v);
        }
        out.extend(a.iter().flatten());
    }
    Ok(Some(out))
}

/// The extremum kernel family of a dtype a statistic fill serves.
pub fn stat_tag(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::Bool | DType::U8 => "u1",
        DType::U16 => "u2",
        DType::I8 => "i1",
        DType::I16 => "i2",
        DType::F16 => "f2",
        DType::I32 => "i4",
        DType::F32 => "f4",
        DType::I64 => "i8",
        DType::F64 => "f8",
        _ => return None,
    })
}

pub const REASONS: super::Reasons = &[];

pub fn message(code: i32, m: &super::MsgCtx) -> String {
    let file_id = m.file_id;
    format!("{file_id}: crop/pad status {code}")
}
