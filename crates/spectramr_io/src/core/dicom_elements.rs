//! Named elements of one DICOM file without its pixels: the parser of `dicom.rs` stops before
//! PixelData, and each element named by keyword (`"EchoTime"`) or tag (`"(0018,0081)"`, the
//! standard dictionary resolves both) comes back as a plain value.
//!
//! Values, as pydicom's converted with `float`/`int`/`str`: DS, FL, FD -> float; IS, US, UL, SS,
//! SL, SV, UV -> int; text VRs -> str with the padding stripped; several values -> a list; an
//! absent or empty element -> None. Peak memory: the parsed data set up to PixelData.
//!
//! A path or an in-memory buffer. Without `force` the file needs the 128-byte preamble and
//! `DICM`; with `force` (pydicom's `dcmread(force=True)`) a missing preamble, `DICM` or file meta
//! group is accepted, framing as `dicom_bytes.rs` decides it.
//!
//! Differences from `pydicom.dcmread(stop_before_pixels=True, force=True)` (pinned in
//! `tests/test_dicom_elements.py`): sequences and binary VRs (OB, OW, UN, AT, ...) are refused
//! by name; a DS or IS that is not a number raises where pydicom keeps the text.

use super::dicom::{Error, open_part10};
use super::dicom_bytes::{object_from_bytes, read_file};
use super::dicom_tags::err_at;
use super::reader::{Attr, Attrs};
use dicom_core::dictionary::DataDictionary;
use dicom_core::value::{PrimitiveValue, Value};
use dicom_core::{Tag, VR};
use dicom_dictionary_std::{StandardDataDictionary, tags};
use dicom_object::file::ReadPreamble;
use dicom_object::{InMemDicomObject, OpenFileOptions};
use std::path::Path;
use std::sync::Arc;

type Res<T> = Result<T, Error>;

fn tag_of(name: &str) -> Res<Tag> {
    StandardDataDictionary
        .parse_tag(name)
        .ok_or_else(|| Error::Key(format!("unknown DICOM keyword or tag {name:?}")))
}

fn one_or_many(mut v: Vec<Attr>) -> Attr {
    match v.len() {
        0 => Attr::None,
        1 => v.swap_remove(0),
        _ => Attr::List(v),
    }
}

fn number(vr: VR, s: &str, name: &str, path: &Path) -> Res<Attr> {
    let t = s.trim_matches(['\0', ' ']);
    let bad = || err_at(path, format!("{name}: {vr:?} value {t:?} is not a number"));
    Ok(match vr {
        VR::IS => Attr::Int(t.parse::<i64>().map_err(|_| bad())?),
        _ => Attr::Float(t.parse::<f64>().map_err(|_| bad())?),
    })
}

fn value(obj: &InMemDicomObject, tag: Tag, name: &str, path: &Path) -> Res<Attr> {
    let Some(el) = obj.get(tag) else {
        return Ok(Attr::None);
    };
    let vr = el.vr();
    let Value::Primitive(p) = el.value() else {
        return Err(Error::Unsupported(format!(
            "{name} is a sequence or pixel item ({vr:?})"
        )));
    };
    let ints = |v: Vec<i64>| Ok(one_or_many(v.into_iter().map(Attr::Int).collect()));
    let floats = |v: Vec<f64>| Ok(one_or_many(v.into_iter().map(Attr::Float).collect()));
    match (vr, p) {
        (_, PrimitiveValue::Empty) => Ok(Attr::None),
        (VR::DS | VR::IS, p) => {
            let strs = p.to_multi_str();
            let v = strs
                .iter()
                .filter(|s| !s.trim_matches(['\0', ' ']).is_empty());
            Ok(one_or_many(
                v.map(|s| number(vr, s, name, path)).collect::<Res<_>>()?,
            ))
        }
        (_, PrimitiveValue::U16(v)) => ints(v.iter().map(|&x| i64::from(x)).collect()),
        (_, PrimitiveValue::I16(v)) => ints(v.iter().map(|&x| i64::from(x)).collect()),
        (_, PrimitiveValue::U32(v)) => ints(v.iter().map(|&x| i64::from(x)).collect()),
        (_, PrimitiveValue::I32(v)) => ints(v.iter().map(|&x| i64::from(x)).collect()),
        (_, PrimitiveValue::I64(v)) => ints(v.to_vec()),
        (_, PrimitiveValue::F32(v)) => floats(v.iter().map(|&x| f64::from(x)).collect()),
        (_, PrimitiveValue::F64(v)) => floats(v.to_vec()),
        (_, PrimitiveValue::Str(_) | PrimitiveValue::Strs(_)) => {
            let strs = p.to_multi_str();
            let v = strs
                .iter()
                .map(|s| Attr::Str(s.trim_end_matches(['\0', ' ']).trim_start().into()));
            Ok(match one_or_many(v.collect()) {
                Attr::Str(s) if s.is_empty() => Attr::None,
                a => a,
            })
        }
        _ => Err(Error::Unsupported(format!(
            "{name} has VR {vr:?}, which this probe does not convert"
        ))),
    }
}

fn wanted_of(names: &[String]) -> Res<Vec<(String, Tag)>> {
    names.iter().map(|n| Ok((n.clone(), tag_of(n)?))).collect()
}

fn collect(obj: &InMemDicomObject, wanted: Vec<(String, Tag)>, label: &Path) -> Res<Attrs> {
    wanted
        .into_iter()
        .map(|(n, tag)| Ok((n.clone(), value(obj, tag, &n, label)?)))
        .collect()
}

/// `{name: value}` for each requested element of a file, from the data set parsed up to
/// PixelData; `force` reads it as `dicom_bytes.rs` does a forced buffer.
pub fn elements(path: &Path, names: &[String], force: bool) -> Res<Attrs> {
    if force {
        return elements_from_bytes(read_file(path)?, names, true, path);
    }
    let wanted = wanted_of(names)?;
    let f = open_part10(path)?
        .ok_or_else(|| err_at(path, "not a DICOM Part 10 file (no DICM magic)"))?;
    let obj = OpenFileOptions::new()
        .read_preamble(ReadPreamble::Always)
        .read_until(tags::PIXEL_DATA)
        .from_reader(f)
        .map_err(|e| err_at(path, e))?;
    collect(&obj, wanted, path)
}

/// [`elements`] of a buffer; `label` names it in messages about a value (parse errors say
/// `<buffer>`).
pub fn elements_from_bytes(
    data: Arc<[u8]>,
    names: &[String],
    force: bool,
    label: &Path,
) -> Res<Attrs> {
    let wanted = wanted_of(names)?;
    collect(&*object_from_bytes(data, force)?, wanted, label)
}
