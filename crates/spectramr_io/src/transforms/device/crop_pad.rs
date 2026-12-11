//! `Crop`, `Pad` and `CropOrPad` on the device: each item becomes one gather through per-axis
//! source maps (the host's `pad_map` sliced by the crop), so a pad-then-crop is one copy. Every
//! image entry on the batch's spatial grid is read and rewritten, as the host stage rewrites
//! every selected image; the maps and fills depend on shapes, options and stream keys only.
//!
//! Tables: per item `ox + oy + oz` int32 source indices (negative: fill), then per key and item
//! 16 bytes of fill. Params: `[ox, oy, oz, stat]`, `stat` 1/2 for a maximum/minimum fill the
//! body takes on the device, as the host does, from the first NaN or first extreme element.

use super::super::super::core::dtype::DType;
use super::super::super::core::error::{Error, Result};
use super::super::super::core::meta::Meta;
use super::super::super::kernels::math::pad::{PadMode, pad_map};
use super::super::super::rng::Stream;
use super::super::fill::fill_bytes;
use super::super::stage::Select;
use super::super::stage::crop_pad::{Crop, CropOrPad, Pad, PadSpec, Six, placement, six};
use super::{Call, Output, Plan, build, image5, input, meta};

/// One item's placement: padding, cropping (both host `Six`s) and the pad spec.
struct Place {
    pad: Six,
    crop: Six,
    mode: PadSpec,
    select: Select,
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
            }
        }
        "Pad" => {
            let p = build::<Pad>(o)?;
            Place {
                pad: p.bounds,
                crop: [0; 6],
                mode: p.mode,
                select: p.select,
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
            let pad = pad.filter(|_| !c.only_crop).unwrap_or([0; 6]);
            let crop = crop.filter(|_| !c.only_pad).unwrap_or([0; 6]);
            Place {
                pad,
                crop,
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
    Ok(m[b..m.len() - e]
        .iter()
        .map(|&v| v.max(-1) as i32)
        .collect())
}

pub(super) fn selected(s: &Select, key: &str) -> bool {
    let has = |l: &Option<Vec<String>>| l.as_ref().map(|v| v.iter().any(|x| x == key));
    has(&s.include) != Some(false) && has(&s.exclude) != Some(true)
}

pub fn describe(call: &Call) -> Result<Plan> {
    let x = input(call, call.image)?;
    let d = image5(call.name, call.image, x)?;
    let src = [d[2], d[3], d[4]];
    let places: Vec<Place> = (0..d[0])
        .map(|k| place(call, k, src))
        .collect::<Result<_>>()?;
    let (mode, value) = places[0].mode.resolve()?;
    let keys: Vec<&(String, super::TensorDesc)> = call
        .inputs
        .iter()
        .filter(|(k, t)| {
            t.shape.len() == x.shape.len()
                && t.shape[2..] == x.shape[2..]
                && selected(&places[0].select, k)
        })
        .collect();
    let mut maps: Vec<i32> = Vec::new();
    let mut out: Option<[usize; 3]> = None;
    for p in &places {
        if p.mode.resolve()? != (mode, value) {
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
            // The host's own refusal (uint16, complex), else this backend's.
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
    Ok(Plan {
        warnings: Vec::new(),
        host: Vec::new(),
        drops: Vec::new(),
        like: Vec::new(),
        reads: keys.iter().map(|(k, _)| k.clone()).collect(),
        outputs,
        tables,
        status: false,
        params: vec![o[0] as f64, o[1] as f64, o[2] as f64, stat],
    })
}

/// The extremum kernel family of a dtype a statistic fill serves.
pub fn stat_tag(d: DType) -> Option<&'static str> {
    Some(match d {
        DType::Bool | DType::U8 => "u1",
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
