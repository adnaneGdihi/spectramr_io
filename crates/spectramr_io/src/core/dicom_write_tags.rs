//! The elements of a written MR image (PS3.3 A.4): what a derived series says of itself, and what
//! it takes from a source file. Only [`COPIED`] is ever taken, and only from a source the caller
//! names; without one the patient and study elements the standard requires are present and empty,
//! and the study is a new one. No date, name or device is made up.
//!
//! A source's text is decoded with its Specific Character Set and written as UTF-8 (ISO_IR 192).
//! A set the parser does not decode in full (code extensions) is refused by name, and so is text
//! that does not decode, or 8-bit text without a declared set, rather than copied garbled.

use super::dicom_acq::Acq;
use super::dicom_bytes::{first_framing, parse};
use super::dicom_label::Part;
use super::dicom_quantise::decimal;
use super::dicom_source::Source;
use super::dicom_tags::{err_at, text};
use super::error::Error;
use super::publish::random16;
use dicom_core::dictionary::{DataDictionary, DataDictionaryEntry};
use dicom_core::value::PrimitiveValue;
use dicom_core::{DataElement, Tag, VR};
use dicom_dictionary_std::{StandardDataDictionary, tags, uids};
use dicom_object::InMemDicomObject as Obj;

type Res<T> = Result<T, Error>;

/// The elements a source may give: patient, study, frame of reference, and how the patient lay.
const COPIED: [Tag; 22] = [
    tags::PATIENT_NAME,
    tags::PATIENT_ID,
    tags::ISSUER_OF_PATIENT_ID,
    tags::PATIENT_BIRTH_DATE,
    tags::PATIENT_SEX,
    tags::PATIENT_AGE,
    tags::PATIENT_SIZE,
    tags::PATIENT_WEIGHT,
    tags::PATIENT_IDENTITY_REMOVED,
    tags::DEIDENTIFICATION_METHOD,
    tags::STUDY_INSTANCE_UID,
    tags::STUDY_DATE,
    tags::STUDY_TIME,
    tags::STUDY_ID,
    tags::STUDY_DESCRIPTION,
    tags::ACCESSION_NUMBER,
    tags::REFERRING_PHYSICIAN_NAME,
    tags::FRAME_OF_REFERENCE_UID,
    tags::POSITION_REFERENCE_INDICATOR,
    tags::PATIENT_POSITION,
    tags::BODY_PART_EXAMINED,
    tags::LATERALITY,
];

/// The keywords of [`COPIED`].
pub fn copied() -> Vec<&'static str> {
    let entry = |&t: &Tag| StandardDataDictionary.by_tag(t);
    COPIED.iter().filter_map(entry).map(|e| e.alias()).collect()
}

/// Single-valued Specific Character Sets the parser decodes.
const CHARSETS: [&str; 17] = [
    "ISO_IR 6",
    "ISO_IR 13",
    "ISO_IR 100",
    "ISO_IR 101",
    "ISO_IR 109",
    "ISO_IR 110",
    "ISO_IR 126",
    "ISO_IR 127",
    "ISO_IR 138",
    "ISO_IR 144",
    "ISO_IR 166",
    "ISO_IR 192",
    "GB18030",
    "GBK",
    "ISO 2022 IR 6",
    "ISO 2022 IR 100",
    "ISO 2022 IR 13",
];

/// Elements of Type 2 (PS3.5 7.4.3): present, and empty when nothing is known.
const REQUIRED: [(Tag, VR); 14] = [
    (tags::PATIENT_NAME, VR::PN),
    (tags::PATIENT_ID, VR::LO),
    (tags::PATIENT_BIRTH_DATE, VR::DA),
    (tags::PATIENT_SEX, VR::CS),
    (tags::STUDY_DATE, VR::DA),
    (tags::STUDY_TIME, VR::TM),
    (tags::STUDY_ID, VR::SH),
    (tags::ACCESSION_NUMBER, VR::SH),
    (tags::REFERRING_PHYSICIAN_NAME, VR::PN),
    (tags::POSITION_REFERENCE_INDICATOR, VR::LO),
    (tags::MANUFACTURER, VR::LO),
    (tags::SCAN_OPTIONS, VR::CS),
    (tags::MR_ACQUISITION_TYPE, VR::CS),
    (tags::ECHO_TRAIN_LENGTH, VR::IS),
];

/// A new unique identifier: `2.25.` and a random UUID in decimal (PS3.5 B.2).
pub fn new_uid() -> Res<String> {
    let mut b = random16()?;
    b[6] = (b[6] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;
    Ok(format!("2.25.{}", u128::from_be_bytes(b)))
}

pub fn put(o: &mut Obj, tag: Tag, vr: VR, v: impl Into<PrimitiveValue>) {
    o.put(DataElement::new(tag, vr, v.into()));
}

/// Decimal strings of `v`, in one element.
pub fn put_ds(o: &mut Obj, tag: Tag, v: &[f64]) {
    let s: Vec<String> = v.iter().map(|&x| decimal(x)).collect();
    put(o, tag, VR::DS, s.join("\\"));
}

/// The elements of [`COPIED`] that `src`, one DICOM file or buffer, has.
fn copy(src: &Source, to: &mut Obj) -> Res<()> {
    if src.series_dir().is_some() {
        return Err(err_at(
            src.label(),
            "source is one DICOM file of the series, not its folder",
        ));
    }
    let h = src.open()?;
    let head = h.head()?.bytes;
    let from = first_framing(&h, &head, false, |f| parse(&h, f, true))?;
    let set = text(&from, tags::SPECIFIC_CHARACTER_SET);
    if let Some(s) = set.as_deref().filter(|s| !CHARSETS.contains(s)) {
        return Err(Error::Unsupported(format!(
            "copying text of the character set {s:?} from {}",
            h.label().display()
        )));
    }
    for el in COPIED.iter().filter_map(|&t| from.get(t)) {
        let tag = el.header().tag;
        let s = el
            .value()
            .to_multi_str()
            .map_err(|e| err_at(h.label(), e))?;
        let garbled =
            |c: char| c == '\u{1b}' || c == '\u{fffd}' || (set.is_none() && !c.is_ascii());
        if s.iter().any(|v| v.contains(garbled)) {
            return Err(Error::Unsupported(format!(
                "the text of {tag} in {} with character set {set:?}",
                h.label().display()
            )));
        }
        to.put(el.clone());
    }
    Ok(())
}

/// What the caller says of the series.
#[derive(Default)]
pub struct Series {
    pub source: Option<Source>,
    pub description: Option<String>,
    pub derivation: Option<String>,
    pub number: Option<i64>,
    /// ImageType value 3, when the values are one part of a complex image.
    pub part: Option<Part>,
    pub acq: Acq,
    pub thickness: Option<f64>,
}

fn acquisition(o: &mut Obj, a: &Acq) -> Res<()> {
    // Type 2 even when unknown.
    for (tag, v) in [(tags::ECHO_TIME, a.te), (tags::REPETITION_TIME, a.tr)] {
        match v {
            Some(v) => put_ds(o, tag, &[v]),
            None => put(o, tag, VR::DS, PrimitiveValue::Empty),
        }
    }
    let rest = [
        (tags::INVERSION_TIME, a.ti),
        (tags::FLIP_ANGLE, a.flip),
        (tags::MAGNETIC_FIELD_STRENGTH, a.b0),
    ];
    for (tag, v) in rest {
        if let Some(v) = v {
            put_ds(o, tag, &[v]);
        }
    }
    match a.pe_dir.as_deref() {
        None => {}
        Some(d @ ("ROW" | "COL")) => put(o, tags::IN_PLANE_PHASE_ENCODING_DIRECTION, VR::CS, d),
        Some(d) => {
            return Err(Error::Value(format!(
                "phase_encode_direction is 'ROW' or 'COL'; got {d:?}"
            )));
        }
    }
    if let Some(b) = a.b_value {
        put(o, tags::DIFFUSION_B_VALUE, VR::FD, b);
    }
    if let Some(g) = a.gradient {
        let v = PrimitiveValue::F64(g.to_vec().into());
        put(o, tags::DIFFUSION_GRADIENT_ORIENTATION, VR::FD, v);
    }
    Ok(())
}

/// The elements every image of the series shares, geometry and pixels aside.
pub fn common(s: &Series) -> Res<Obj> {
    let mut o = Obj::new_empty();
    for (tag, vr) in REQUIRED {
        put(&mut o, tag, vr, PrimitiveValue::Empty);
    }
    if let Some(src) = &s.source {
        copy(src, &mut o)?;
    }
    for tag in [tags::STUDY_INSTANCE_UID, tags::FRAME_OF_REFERENCE_UID] {
        if text(&o, tag).is_none() {
            put(&mut o, tag, VR::UI, new_uid()?);
        }
    }
    put(&mut o, tags::SPECIFIC_CHARACTER_SET, VR::CS, "ISO_IR 192");
    put(&mut o, tags::SOP_CLASS_UID, VR::UI, uids::MR_IMAGE_STORAGE);
    put(&mut o, tags::MODALITY, VR::CS, "MR");
    put(&mut o, tags::SERIES_INSTANCE_UID, VR::UI, new_uid()?);
    let number = s
        .number
        .map_or(PrimitiveValue::Empty, |n| n.to_string().into());
    put(&mut o, tags::SERIES_NUMBER, VR::IS, number);
    // Value 3 is a defined term for MR (PS3.3 C.8.3.1.1.1): OTHER unless it names the part.
    let part = s.part.map_or("OTHER", |p| p.code());
    let kind = format!("DERIVED\\SECONDARY\\{part}");
    put(&mut o, tags::IMAGE_TYPE, VR::CS, kind);
    let version = concat!("spectramr_io ", env!("CARGO_PKG_VERSION"));
    put(&mut o, tags::SOFTWARE_VERSIONS, VR::LO, version);
    // Type 1: the defined terms for a sequence that is not a named one (PS3.3 C.8.3.1).
    put(&mut o, tags::SCANNING_SEQUENCE, VR::CS, "RM");
    put(&mut o, tags::SEQUENCE_VARIANT, VR::CS, "NONE");
    let words = [
        (tags::SERIES_DESCRIPTION, VR::LO, &s.description, 64),
        (tags::DERIVATION_DESCRIPTION, VR::ST, &s.derivation, 1024),
    ];
    for (tag, vr, v, most) in words {
        if let Some(v) = v {
            if v.chars().count() > most || (vr == VR::LO && v.contains(['\\', '\n', '\r'])) {
                return Err(Error::Value(format!(
                    "{v:?} does not fit element {tag}: at most {most} characters, no backslash"
                )));
            }
            put(&mut o, tag, vr, v.as_str());
        }
    }
    acquisition(&mut o, &s.acq)?;
    Ok(o)
}
