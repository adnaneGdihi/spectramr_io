//! What tells one volume of a DICOM folder from another beyond its acquisition parameters
//! (`dicom_acq.rs`): the image type, the part of a complex image, the time position and the
//! acquisition number, for a classic file from its top level and for an Enhanced MR file from its
//! functional groups (PS3.3 C.8.13.3.1, C.7.6.16.2.2). A part not written in a public element is
//! read from GE's documented private Raw Data Type (0043,xx2F) of the block "GEMS_PARM_01".

use super::dicom_tags::{group_items, item, private, text};
use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject as Obj;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    Magnitude,
    Phase,
    Real,
    Imaginary,
}

impl Part {
    /// In a file's `Raw Data Type` order (GE): 0 magnitude, 1 phase, 2 real, 3 imaginary.
    pub const ALL: [Part; 4] = [Part::Magnitude, Part::Phase, Part::Real, Part::Imaginary];

    pub fn name(self) -> &'static str {
        ["magnitude", "phase", "real", "imaginary"][self as usize]
    }

    /// ImageType value 3 of a classic MR image: `M`, `P`, `R`, `I`.
    pub fn code(self) -> &'static str {
        ["M", "P", "R", "I"][self as usize]
    }

    /// One ImageType value or a ComplexImageComponent: `M`, `M_FFE`, `MAGNITUDE`, `PHASE MAP`, ...
    fn of(v: &str) -> Option<Part> {
        let v = v.trim();
        Part::ALL.into_iter().find(|p| {
            let c = p.code();
            v == c
                || v.eq_ignore_ascii_case(p.name())
                || (v.starts_with(c) && v[1..].starts_with('_'))
                || (*p == Part::Phase && v == "PHASE MAP")
        })
    }
}

/// The labels of one frame, or of every frame of a file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Label {
    /// ImageType, or the FrameType of an Enhanced MR frame, values joined by `\`.
    pub image_type: String,
    pub part: Option<Part>,
    /// TemporalPositionIdentifier, or an Enhanced MR frame's TemporalPositionIndex.
    pub time: Option<i64>,
    pub acquisition: Option<i64>,
}

fn int(obj: &Obj, tag: Tag) -> Option<i64> {
    obj.get(tag)?.value().to_int().ok()
}

fn top(obj: &Obj) -> Label {
    let image_type = text(obj, tags::IMAGE_TYPE).unwrap_or_default();
    // Values 1 and 2 say how the pixels were made; the part, if any, comes after them.
    let part = image_type.split('\\').skip(2).find_map(Part::of);
    let raw = || {
        let el = private(obj, 0x0043, "GEMS_PARM_01", 0x2F)?;
        let code: usize = el.value().to_int().ok()?;
        Part::ALL.get(code).copied()
    };
    Label {
        part: part.or_else(raw),
        image_type,
        time: int(obj, tags::TEMPORAL_POSITION_IDENTIFIER),
        acquisition: int(obj, tags::ACQUISITION_NUMBER),
    }
}

/// `base` with what one functional group item says.
fn overlay(base: &Label, group: &Obj) -> Label {
    let mut l = base.clone();
    if let Some(t) = item(group, tags::MR_IMAGE_FRAME_TYPE_SEQUENCE) {
        l.image_type = text(t, tags::FRAME_TYPE).unwrap_or(l.image_type);
        let named = text(t, tags::COMPLEX_IMAGE_COMPONENT);
        l.part = named.and_then(|c| Part::of(&c)).or(l.part);
    }
    if let Some(c) = item(group, tags::FRAME_CONTENT_SEQUENCE) {
        l.time = int(c, tags::TEMPORAL_POSITION_INDEX).or(l.time);
        l.acquisition = int(c, tags::FRAME_ACQUISITION_NUMBER).or(l.acquisition);
    }
    l
}

/// One label when every frame has the same, else one per frame.
pub fn labels(obj: &Obj) -> Vec<Label> {
    let (shared, frames) = group_items(obj);
    let mut base = top(obj);
    if let Some(s) = shared {
        base = overlay(&base, s);
    }
    let all: Vec<Label> = frames.iter().map(|f| overlay(&base, f)).collect();
    match all.first() {
        None => vec![base],
        Some(a) if all.iter().all(|b| a == b) => vec![a.clone()],
        Some(_) => all,
    }
}

#[cfg(test)]
mod tests {
    use super::Part;

    #[test]
    fn parts_are_read_from_whole_values_only() {
        let part = |v| Part::of(v).map(Part::name);
        for (v, p) in [
            ("M", Some("magnitude")),
            ("M_FFE", Some("magnitude")),
            ("PHASE MAP", Some("phase")),
            ("IMAGINARY", Some("imaginary")),
            ("R", Some("real")),
            ("MPR", None),
            ("MIXED", None),
            ("PRIMARY", None),
            ("IP", None),
        ] {
            assert_eq!(part(v), p, "{v}");
        }
    }
}
