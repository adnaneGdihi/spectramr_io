//! Tag access for the DICOM reader: numbers and strings of one data set, the Enhanced MR
//! functional-group lookup (PS3.3 C.7.6.16) and the per-frame plane and rescale it yields.
//! Tag numbers are those of PS3.6 as `dicom-dictionary-std` spells them.

use super::error::Error;
use dicom_core::Tag;
use dicom_core::value::{PrimitiveValue, Value};
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject as Obj;
use dicom_object::mem::InMemElement;
use std::fmt::Display;
use std::path::Path;

type Res<T> = Result<T, Error>;

pub fn err_at(path: &Path, e: impl Display) -> Error {
    Error::Value(format!("{}: {e}", path.display()))
}

pub fn floats(obj: &Obj, tag: Tag, path: &Path) -> Res<Option<Vec<f64>>> {
    let Some(el) = obj.get(tag) else {
        return Ok(None);
    };
    if let Value::Primitive(PrimitiveValue::F64(v)) = el.value() {
        return Ok(Some(v.to_vec()));
    }
    let strs = el.value().to_multi_str().map_err(|e| err_at(path, e))?;
    let parsed: Result<Vec<f64>, _> = strs.iter().map(|s| s.trim().parse::<f64>()).collect();
    let v = parsed.map_err(|e| err_at(path, format!("tag {tag}: {e}")))?;
    Ok(if v.is_empty() { None } else { Some(v) })
}

pub fn one(obj: &Obj, tag: Tag, path: &Path) -> Res<Option<f64>> {
    Ok(floats(obj, tag, path)?.and_then(|v| v.first().copied()))
}

/// A count or code: an integer in `0..=u32::MAX`, anything else raises.
pub fn uint(obj: &Obj, tag: Tag, path: &Path) -> Res<Option<usize>> {
    match one(obj, tag, path)? {
        Some(x) if x.fract() == 0.0 && (0.0..=f64::from(u32::MAX)).contains(&x) => {
            Ok(Some(x as usize))
        }
        Some(x) => Err(err_at(
            path,
            format!("tag {tag}: {x} is not an integer in 0..={}", u32::MAX),
        )),
        None => Ok(None),
    }
}

/// `N` finite values, or None when the tag is absent; any other count or a NaN/inf raises.
pub fn fixed<const N: usize>(
    obj: &Obj,
    tag: Tag,
    name: &str,
    path: &Path,
) -> Res<Option<[f64; N]>> {
    let Some(v) = floats(obj, tag, path)? else {
        return Ok(None);
    };
    let arr: [f64; N] = v
        .as_slice()
        .try_into()
        .map_err(|_| err_at(path, format!("{name} has {} values, needs {N}", v.len())))?;
    if arr.iter().any(|x| !x.is_finite()) {
        return Err(err_at(path, format!("{name} {arr:?} is not finite")));
    }
    Ok(Some(arr))
}

/// Text values joined by `\`, NUL and space padding trimmed; None when absent or empty.
pub fn text(obj: &Obj, tag: Tag) -> Option<String> {
    let s = obj.get(tag)?.value().to_multi_str().ok()?.join("\\");
    let s = s.trim_matches(['\0', ' ']).to_string();
    (!s.is_empty()).then_some(s)
}

/// Where one frame's pixels sit and how they scale; every field is optional in the file.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Plane {
    pub ipp: Option<[f64; 3]>,
    pub iop: Option<[f64; 6]>,
    pub ps: Option<[f64; 2]>,
    pub rescale: Option<(f64, f64)>,
}

/// Rescale when either tag exists, the absent one at its identity (slope 1, intercept 0), as
/// the pydicom-era `DicomStrategy` applied it (PS3.3 C.11.1.1.2 requires both); a non-finite
/// value raises.
fn rescale(obj: &Obj, path: &Path) -> Res<Option<(f64, f64)>> {
    let s = fixed::<1>(obj, tags::RESCALE_SLOPE, "RescaleSlope", path)?;
    let i = fixed::<1>(obj, tags::RESCALE_INTERCEPT, "RescaleIntercept", path)?;
    Ok(match (s, i) {
        (None, None) => None,
        (s, i) => Some((s.map_or(1.0, |s| s[0]), i.map_or(0.0, |i| i[0]))),
    })
}

pub fn top_plane(obj: &Obj, path: &Path) -> Res<Plane> {
    Ok(Plane {
        ipp: fixed(
            obj,
            tags::IMAGE_POSITION_PATIENT,
            "ImagePositionPatient",
            path,
        )?,
        iop: fixed(
            obj,
            tags::IMAGE_ORIENTATION_PATIENT,
            "ImageOrientationPatient",
            path,
        )?,
        ps: fixed(obj, tags::PIXEL_SPACING, "PixelSpacing", path)?,
        rescale: rescale(obj, path)?,
    })
}

/// The first item of sequence `seq`.
pub fn item(obj: &Obj, seq: Tag) -> Option<&Obj> {
    obj.get(seq)?.items()?.first()
}

/// An Enhanced MR file's shared functional group and its per-frame groups (empty when absent).
pub fn group_items(obj: &Obj) -> (Option<&Obj>, &[Obj]) {
    let frames = obj.get(tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE);
    (
        item(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE),
        frames.and_then(|e| e.items()).unwrap_or(&[]),
    )
}

/// The per-frame values `all`, one entry when they are equal; `base` when there are no frames.
pub fn per_frame<T: PartialEq>(base: T, mut all: Vec<T>) -> Vec<T> {
    if all.is_empty() {
        return vec![base];
    }
    if all.iter().all(|v| *v == all[0]) {
        all.truncate(1);
    }
    all
}

/// The item of macro `seq` for one frame: per-frame, else shared; in both groups it raises.
fn macro_item<'a>(
    frame: Option<&'a Obj>,
    shared: Option<&'a Obj>,
    seq: Tag,
    k: usize,
    path: &Path,
) -> Res<Option<&'a Obj>> {
    match (
        frame.and_then(|f| item(f, seq)),
        shared.and_then(|s| item(s, seq)),
    ) {
        (Some(_), Some(_)) => Err(err_at(
            path,
            format!(
                "the {} macro ({seq}) is in both the shared and the per-frame functional groups \
                 (frame {k}); PS3.3 C.7.6.16 allows one",
                macro_name(seq)
            ),
        )),
        (a, b) => Ok(a.or(b)),
    }
}

fn macro_name(seq: Tag) -> &'static str {
    match seq {
        tags::PIXEL_MEASURES_SEQUENCE => "PixelMeasures",
        tags::PLANE_POSITION_SEQUENCE => "PlanePosition",
        tags::PLANE_ORIENTATION_SEQUENCE => "PlaneOrientation",
        tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE => "PixelValueTransformation",
        _ => "functional group",
    }
}

/// One plane per frame. Without functional groups the top-level tags apply, and a legacy
/// multi-frame file has no per-frame position. With them, each macro comes from the per-frame
/// group, else the shared group, else (except the position of a multi-frame file) the top level.
pub fn planes(obj: &Obj, frames: usize, path: &Path) -> Res<Vec<Plane>> {
    let top = top_plane(obj, path)?;
    let shared = item(obj, tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE);
    let per = obj
        .get(tags::PER_FRAME_FUNCTIONAL_GROUPS_SEQUENCE)
        .and_then(|e| e.items());
    if shared.is_none() && per.is_none() {
        let ipp = if frames == 1 { top.ipp } else { None };
        return Ok(vec![Plane { ipp, ..top }; frames]);
    }
    if let Some(p) = per
        && p.len() != frames
    {
        return Err(err_at(
            path,
            format!(
                "{} per-frame functional groups for {frames} frames",
                p.len()
            ),
        ));
    }
    let mut out = Vec::with_capacity(frames);
    for k in 0..frames {
        let f = per.and_then(|p| p.get(k));
        let group = |seq| macro_item(f, shared, seq, k, path);
        let ipp = match group(tags::PLANE_POSITION_SEQUENCE)? {
            Some(m) => fixed(
                m,
                tags::IMAGE_POSITION_PATIENT,
                "ImagePositionPatient",
                path,
            )?,
            None if frames == 1 => top.ipp,
            None => None,
        };
        let iop = match group(tags::PLANE_ORIENTATION_SEQUENCE)? {
            Some(m) => fixed(
                m,
                tags::IMAGE_ORIENTATION_PATIENT,
                "ImageOrientationPatient",
                path,
            )?,
            None => top.iop,
        };
        let ps = match group(tags::PIXEL_MEASURES_SEQUENCE)? {
            Some(m) => fixed(m, tags::PIXEL_SPACING, "PixelSpacing", path)?,
            None => top.ps,
        };
        let rescale = match group(tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE)? {
            Some(m) => rescale(m, path)?,
            None => top.rescale,
        };
        out.push(Plane {
            ipp,
            iop,
            ps,
            rescale,
        });
    }
    Ok(out)
}

/// Element `el` (0x00..=0xFF) of the private block `creator` reserves in `group` (PS3.5 7.8.1).
pub fn private<'a>(obj: &'a Obj, group: u16, creator: &str, el: u16) -> Option<&'a InMemElement> {
    // Private creators sit at elements 0x10..=0xFF; walk the group, not 240 keys.
    let in_group = obj.iter().map(|e| e.header().tag).filter(|t| t.0 == group);
    in_group
        .filter(|t| (0x10..=0xFF).contains(&t.1))
        .find(|&t| text(obj, t).as_deref() == Some(creator))
        .and_then(|t| obj.get(Tag(group, (t.1 << 8) | el)))
}

/// A private US value; an implicit VR file gives it as the two bytes of an unknown VR.
pub fn private_u16(el: &InMemElement) -> Option<u16> {
    match el.value().primitive()? {
        PrimitiveValue::U8(b) => Some(u16::from_le_bytes(b.as_slice().try_into().ok()?)),
        _ => el.value().to_int().ok(),
    }
}

/// A private decimal or integer string, also as the bytes of an unknown VR.
pub fn private_number(el: &InMemElement) -> Option<f64> {
    let b = el.value().to_bytes().ok()?;
    let s = std::str::from_utf8(&b).ok()?.split('\\').next()?;
    s.trim_matches(['\0', ' ']).parse().ok()
}

/// `N` private FD values, also as the bytes of an unknown VR.
pub fn private_doubles<const N: usize>(el: &InMemElement) -> Option<[f64; N]> {
    let v: Vec<f64> = match el.value().primitive()? {
        PrimitiveValue::U8(b) if b.len() == 8 * N => {
            let w = b.as_chunks::<8>().0;
            w.iter().map(|w| f64::from_le_bytes(*w)).collect()
        }
        PrimitiveValue::F64(v) => v.to_vec(),
        _ => return None,
    };
    let v: [f64; N] = v.try_into().ok()?;
    v.iter().all(|x| x.is_finite()).then_some(v)
}

/// Why a file is a Siemens mosaic: ImageType names MOSAIC, or the private
/// NumberOfImagesInMosaic (0019,xx0A) under creator "SIEMENS MR HEADER" is present.
pub fn mosaic(obj: &Obj) -> Option<String> {
    if text(obj, tags::IMAGE_TYPE).is_some_and(|t| t.split('\\').any(|v| v.trim() == "MOSAIC")) {
        return Some("ImageType names MOSAIC".into());
    }
    private(obj, 0x0019, "SIEMENS MR HEADER", 0x0A).map(|e| {
        format!(
            "Siemens NumberOfImagesInMosaic {} is present",
            e.header().tag
        )
    })
}
