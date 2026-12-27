//! MR acquisition parameters a DICOM read reports in its attrs. A classic MR image carries them
//! at the top level; an Enhanced MR image in functional-group macros, which a single volume needs to
//! agree across frames (`dicom_split.rs` tells the volumes of a mixed file apart). Tags (PS3.6): RepetitionTime (0018,0080), EchoTime (0018,0081), FlipAngle (0018,1314),
//! MagneticFieldStrength (0018,0087), InPlanePhaseEncodingDirection (0018,1312),
//! DiffusionBValue (0018,9087), DiffusionGradientOrientation (0018,9089); Enhanced MR reports
//! EffectiveEchoTime (0018,9082) as the echo time, and InversionTimes (0018,9079), when there is one,
//! as InversionTime (0018,0082). Siemens files without the public diffusion elements carry the
//! b-value and the direction (patient axes) in the documented private (0019,xx0C) and (0019,xx0E).

use super::dicom_tags::{
    err_at, fixed, floats, group_items, item, per_frame, private, private_doubles, private_number,
    text,
};
use super::error::Error;
use super::reader::Attr;
use dicom_core::Tag;
use dicom_dictionary_std::tags;
use dicom_object::InMemDicomObject as Obj;
use std::path::Path;

type Res<T> = Result<T, Error>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Acq {
    pub tr: Option<f64>,
    pub te: Option<f64>,
    pub flip: Option<f64>,
    pub b0: Option<f64>,
    pub pe_dir: Option<String>,
    pub b_value: Option<f64>,
    pub gradient: Option<[f64; 3]>,
    pub ti: Option<f64>,
}

fn num(obj: Option<&Obj>, tag: Tag, name: &str, path: &Path) -> Res<Option<f64>> {
    Ok(match obj {
        Some(o) => fixed::<1>(o, tag, name, path)?.map(|v| v[0]),
        None => None,
    })
}

/// The parameters one data set (the file, or one functional-group item) carries.
fn from(obj: &Obj, top: &Obj, path: &Path) -> Res<Acq> {
    let timing = item(obj, tags::MR_TIMING_AND_RELATED_PARAMETERS_SEQUENCE).or(Some(obj));
    let echo = item(obj, tags::MR_ECHO_SEQUENCE);
    let fov = item(obj, tags::MRFOV_GEOMETRY_SEQUENCE).unwrap_or(obj);
    let diff = item(obj, tags::MR_DIFFUSION_SEQUENCE).unwrap_or(obj);
    let ti = match item(obj, tags::MR_MODIFIER_SEQUENCE) {
        Some(m) => floats(m, tags::INVERSION_TIMES, path)?.filter(|v| v.len() == 1),
        None => floats(obj, tags::INVERSION_TIME, path)?,
    };
    let grad = item(diff, tags::DIFFUSION_GRADIENT_DIRECTION_SEQUENCE).unwrap_or(diff);
    Ok(Acq {
        tr: num(timing, tags::REPETITION_TIME, "RepetitionTime", path)?,
        te: match echo {
            Some(e) => num(
                Some(e),
                tags::EFFECTIVE_ECHO_TIME,
                "EffectiveEchoTime",
                path,
            )?,
            None => num(Some(obj), tags::ECHO_TIME, "EchoTime", path)?,
        },
        flip: num(timing, tags::FLIP_ANGLE, "FlipAngle", path)?,
        b0: num(
            Some(top),
            tags::MAGNETIC_FIELD_STRENGTH,
            "MagneticFieldStrength",
            path,
        )?,
        pe_dir: text(fov, tags::IN_PLANE_PHASE_ENCODING_DIRECTION),
        b_value: num(Some(diff), tags::DIFFUSION_B_VALUE, "DiffusionBValue", path)?,
        gradient: fixed(
            grad,
            tags::DIFFUSION_GRADIENT_ORIENTATION,
            "DiffusionGradientOrientation",
            path,
        )?,
        ti: ti.and_then(|v| v.first().copied()),
    })
}

/// Siemens' private b-value and direction, where the file has no public ones.
fn siemens(obj: &Obj, a: Acq) -> Acq {
    let el = |e| private(obj, 0x0019, "SIEMENS MR HEADER", e);
    Acq {
        b_value: a.b_value.or_else(|| private_number(el(0x0C)?)),
        gradient: a.gradient.or_else(|| private_doubles(el(0x0E)?)),
        ..a
    }
}

/// Field-wise merge: a field the item lacks keeps the file's value.
fn overlay(base: &Acq, over: Acq) -> Acq {
    Acq {
        tr: over.tr.or(base.tr),
        te: over.te.or(base.te),
        flip: over.flip.or(base.flip),
        b0: over.b0.or(base.b0),
        pe_dir: over.pe_dir.or_else(|| base.pe_dir.clone()),
        b_value: over.b_value.or(base.b_value),
        gradient: over.gradient.or(base.gradient),
        ti: over.ti.or(base.ti),
    }
}

/// The file's parameters: one entry when every frame has the same, else one per frame. An Enhanced
/// MR file's shared group, then each per-frame group, overlay the top level.
pub fn acquisitions(obj: &Obj, path: &Path) -> Res<Vec<Acq>> {
    let mut acq = siemens(obj, from(obj, obj, path)?);
    let (shared, frames) = group_items(obj);
    if let Some(shared) = shared {
        acq = overlay(&acq, from(shared, obj, path)?);
    }
    let all = frames
        .iter()
        .map(|f| Ok(overlay(&acq, from(f, obj, path)?)))
        .collect::<Res<Vec<Acq>>>()?;
    Ok(per_frame(acq, all))
}

/// Refuse a file read as one volume whose frames differ in a parameter [`differs`] compares.
pub fn one_acquisition(all: &[Acq], path: &Path) -> Res<()> {
    let hit = all
        .iter()
        .enumerate()
        .find_map(|(k, a)| Some((k, differs(&all[0], a)?)));
    match hit {
        Some((k, name)) => Err(err_at(
            path,
            format!("{name} differs between frame 0 and frame {k}; the file mixes acquisitions"),
        )),
        None => Ok(()),
    }
}

/// The DICOM keyword of the first field on which two acquisitions differ. The inversion time is
/// not compared: slices of one volume may each have their own.
pub fn differs(a: &Acq, b: &Acq) -> Option<&'static str> {
    [
        (a.tr != b.tr, "RepetitionTime"),
        (a.te != b.te, "EchoTime"),
        (a.flip != b.flip, "FlipAngle"),
        (a.b0 != b.b0, "MagneticFieldStrength"),
        (a.pe_dir != b.pe_dir, "InPlanePhaseEncodingDirection"),
        (a.b_value != b.b_value, "DiffusionBValue"),
        (a.gradient != b.gradient, "DiffusionGradientOrientation"),
    ]
    .into_iter()
    .find_map(|(d, n)| d.then_some(n))
}

impl Acq {
    /// The parameters that are present, as `write_dicom` takes them: the `COLUMN` of an Enhanced MR
    /// file is a written image's `COL`, and a direction that is neither row nor column is left out.
    pub fn writable(&self) -> Vec<(String, Attr)> {
        let pe_dir = match self.pe_dir.as_deref() {
            Some("ROW") => Some("ROW".into()),
            Some("COL" | "COLUMN") => Some("COL".into()),
            _ => None,
        };
        let a = Acq {
            pe_dir,
            ..self.clone()
        };
        let mut out = a.attrs();
        out.retain(|(_, v)| !matches!(v, Attr::None));
        out
    }

    /// The attrs entries; an absent parameter is None, never a default.
    pub fn attrs(&self) -> Vec<(String, Attr)> {
        let grad = self
            .gradient
            .map(|g| Attr::Tuple(g.iter().map(|&v| v.into()).collect()));
        vec![
            ("repetition_time".into(), self.tr.into()),
            ("echo_time".into(), self.te.into()),
            ("flip_angle".into(), self.flip.into()),
            ("magnetic_field_strength".into(), self.b0.into()),
            (
                "phase_encode_direction".into(),
                self.pe_dir.as_deref().into(),
            ),
            ("diffusion_b_value".into(), self.b_value.into()),
            (
                "diffusion_gradient_orientation".into(),
                grad.unwrap_or(Attr::None),
            ),
            ("inversion_time".into(), self.ti.into()),
        ]
    }
}
