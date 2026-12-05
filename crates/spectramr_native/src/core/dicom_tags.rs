//! Tag access for the DICOM reader: numbers and strings of one data set, the Enhanced MR
//! functional-group lookup (PS3.3 C.7.6.16) and the per-frame plane and rescale it yields.
//! Tag numbers are those of PS3.6 as `dicom-dictionary-std` spells them.

use super::error::Error;
use dicom_core::Tag;
use dicom_core::value::{PrimitiveValue, Value};
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject as Obj;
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

fn top_plane(obj: &Obj, path: &Path) -> Res<Plane> {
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

fn first_item(obj: Option<&Obj>, seq: Tag) -> Option<&Obj> {
    obj?.get(seq)?.items()?.first()
}

/// The item of macro `seq` for one frame: per-frame, else shared; in both groups it raises.
fn macro_item<'a>(
    frame: Option<&'a Obj>,
    shared: Option<&'a Obj>,
    seq: Tag,
    k: usize,
    path: &Path,
) -> Res<Option<&'a Obj>> {
    match (first_item(frame, seq), first_item(shared, seq)) {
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
    let shared = first_item(Some(obj), tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE);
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
        let item = |seq| macro_item(f, shared, seq, k, path);
        let ipp = match item(tags::PLANE_POSITION_SEQUENCE)? {
            Some(m) => fixed(
                m,
                tags::IMAGE_POSITION_PATIENT,
                "ImagePositionPatient",
                path,
            )?,
            None if frames == 1 => top.ipp,
            None => None,
        };
        let iop = match item(tags::PLANE_ORIENTATION_SEQUENCE)? {
            Some(m) => fixed(
                m,
                tags::IMAGE_ORIENTATION_PATIENT,
                "ImageOrientationPatient",
                path,
            )?,
            None => top.iop,
        };
        let ps = match item(tags::PIXEL_MEASURES_SEQUENCE)? {
            Some(m) => fixed(m, tags::PIXEL_SPACING, "PixelSpacing", path)?,
            None => top.ps,
        };
        let rescale = match item(tags::PIXEL_VALUE_TRANSFORMATION_SEQUENCE)? {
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

/// Why a file is a Siemens mosaic: ImageType names MOSAIC, or the private
/// NumberOfImagesInMosaic (0019,xx0A) under creator "SIEMENS MR HEADER" is present.
/// The CSA header blob (0029,xx10) is not parsed.
pub fn mosaic(obj: &Obj) -> Option<String> {
    if text(obj, tags::IMAGE_TYPE).is_some_and(|t| t.split('\\').any(|v| v.trim() == "MOSAIC")) {
        return Some("ImageType names MOSAIC".into());
    }
    // Private creators of group 0019 sit at elements 0x10..=0xFF; walk the group, not 240 keys.
    let group = obj.iter().map(|e| e.header().tag).filter(|t| t.0 == 0x0019);
    group
        .filter(|t| (0x10..=0xFF).contains(&t.1))
        .find_map(|t| {
            let el = Tag(0x0019, (t.1 << 8) | 0x0A);
            (text(obj, t).as_deref() == Some("SIEMENS MR HEADER") && obj.get(el).is_some())
                .then(|| format!("Siemens NumberOfImagesInMosaic {el} is present"))
        })
}
