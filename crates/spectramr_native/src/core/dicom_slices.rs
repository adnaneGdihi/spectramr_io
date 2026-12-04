//! Consistency of the slices of one DICOM volume, and the fallback order without positions.
//! Every slice must share Rows x Columns, sample type, SeriesInstanceUID, photometric,
//! acquisition parameters, ImageOrientationPatient (|difference| <= 1e-4 per cosine) and
//! PixelSpacing (relative 1e-6); positions are all present or all absent.

use super::dicom::{Error, Header};
use super::dicom_acq::differs;
use super::dicom_geometry::Slice;

type Res<T> = Result<T, Error>;

const IOP_TOL: f64 = 1e-4;
const PS_RTOL: f64 = 1e-6;

fn bad<T>(m: String) -> Res<T> {
    Err(Error::Value(m))
}

/// A slice's name in messages: its file, and its frame in a multi-frame file.
pub fn label(files: &[Header], s: &Slice) -> String {
    let h = &files[s.file];
    let name = h.path.file_name().unwrap_or_default().to_string_lossy();
    if h.frames > 1 {
        format!("{name} frame {}", s.frame)
    } else {
        name.into_owned()
    }
}

/// Header fields every file of a series must share.
pub fn same_files(files: &[Header]) -> Res<()> {
    let a = &files[0];
    let an = a.path.display();
    for b in &files[1..] {
        let bn = b.path.display();
        let differ = |what: &str, x: String, y: String| {
            bad(format!(
                "{bn}: {what} {y} differs from {an} ({x}); the folder mixes series"
            ))
        };
        if b.frames > 1 || a.frames > 1 {
            return bad(format!(
                "{bn}: a series folder of multi-frame files is not supported"
            ));
        }
        if (a.rows, a.cols) != (b.rows, b.cols) {
            return differ(
                "Rows x Columns",
                format!("{}x{}", a.rows, a.cols),
                format!("{}x{}", b.rows, b.cols),
            );
        }
        if a.kind() != b.kind() || a.bits_stored != b.bits_stored {
            return differ(
                "sample type",
                format!("{:?}/{}", a.kind(), a.bits_stored),
                format!("{:?}/{}", b.kind(), b.bits_stored),
            );
        }
        if a.series_uid != b.series_uid {
            return differ(
                "SeriesInstanceUID",
                a.series_uid.clone(),
                b.series_uid.clone(),
            );
        }
        if a.photometric != b.photometric {
            return differ(
                "PhotometricInterpretation",
                format!("{:?}", a.photometric),
                format!("{:?}", b.photometric),
            );
        }
        if let Some(name) = differs(&a.acq, &b.acq) {
            return differ(name, format!("{:?}", a.acq), format!("{:?}", b.acq));
        }
    }
    Ok(())
}

/// Orientation and pixel spacing agree across slices; presence of each is all or none.
pub fn same_planes(files: &[Header], s: &[Slice]) -> Res<()> {
    let (a, an) = (&s[0].plane, label(files, &s[0]));
    for t in &s[1..] {
        let (b, bn) = (&t.plane, label(files, t));
        let close = match (a.iop, b.iop) {
            (Some(x), Some(y)) => x.iter().zip(&y).all(|(p, q)| (p - q).abs() <= IOP_TOL),
            (x, y) => x.is_none() && y.is_none(),
        };
        if !close {
            return bad(format!(
                "{bn}: ImageOrientationPatient {:?} differs from {an} ({:?})",
                b.iop, a.iop
            ));
        }
        let close = match (a.ps, b.ps) {
            (Some(x), Some(y)) => x
                .iter()
                .zip(&y)
                .all(|(p, q)| (p - q).abs() <= PS_RTOL * p.abs()),
            (x, y) => x.is_none() && y.is_none(),
        };
        if !close {
            return bad(format!(
                "{bn}: PixelSpacing {:?} differs from {an} ({:?})",
                b.ps, a.ps
            ));
        }
        if a.ipp.is_some() != b.ipp.is_some() {
            let (has, lacks) = if a.ipp.is_some() {
                (&an, &bn)
            } else {
                (&bn, &an)
            };
            return bad(format!(
                "{lacks}: ImagePositionPatient is missing while {has} has one"
            ));
        }
    }
    Ok(())
}

/// Without positions a series is ordered by InstanceNumber, which must be present and unique.
pub fn order_by_instance(files: &[Header], s: &mut [Slice]) -> Res<()> {
    let missing: Vec<String> = s
        .iter()
        .filter(|t| files[t.file].instance.is_none())
        .map(|t| label(files, t))
        .collect();
    if !missing.is_empty() {
        return bad(format!(
            "InstanceNumber missing on {missing:?} and no ImagePositionPatient; cannot order the series"
        ));
    }
    s.sort_by_key(|t| files[t.file].instance);
    if let Some(w) = s
        .windows(2)
        .find(|w| files[w[0].file].instance == files[w[1].file].instance)
    {
        return bad(format!(
            "{} and {} share InstanceNumber {}; the folder mixes series",
            label(files, &w[0]),
            label(files, &w[1]),
            files[w[0].file].instance.unwrap_or_default()
        ));
    }
    Ok(())
}
