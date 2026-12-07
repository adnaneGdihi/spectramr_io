//! The `dicom` route's `volume` against a scalar reference: a positioned series laid out as
//! `(1, D, H, W)` in the plan's float dtype with an affine, and the refusals (missing, corrupt,
//! no affine, a sliced read).

use super::super::core::error::Error;
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::tests_files::scratch;
use super::universal_dicom::volume;
use dicom_core::value::PrimitiveValue;
use dicom_core::{DataElement, VR};
use dicom_dictionary_std::tags;
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use std::path::Path;

const EXPLICIT_LE: &str = "1.2.840.10008.1.2.1";

/// A 2x3 uint16 slice: sample `j` of instance `n` is `100 * n + j`; positioned when `z` is given.
fn slice(dir: &Path, n: u16, z: Option<f64>) -> String {
    let mut obj = InMemDicomObject::new_empty();
    let us = |v: u16| PrimitiveValue::from(v);
    for (tag, v) in [
        (tags::ROWS, 2),
        (tags::COLUMNS, 3),
        (tags::BITS_ALLOCATED, 16),
        (tags::BITS_STORED, 16),
        (tags::HIGH_BIT, 15),
        (tags::PIXEL_REPRESENTATION, 0),
        (tags::SAMPLES_PER_PIXEL, 1),
    ] {
        obj.put(DataElement::new(tag, VR::US, us(v)));
    }
    let is = PrimitiveValue::from(n.to_string());
    obj.put(DataElement::new(tags::INSTANCE_NUMBER, VR::IS, is));
    if let Some(z) = z {
        let ds = |v: &[f64]| PrimitiveValue::F64(v.iter().copied().collect());
        let geometry = [
            (tags::IMAGE_POSITION_PATIENT, ds(&[-12.5, 3.25, z])),
            (
                tags::IMAGE_ORIENTATION_PATIENT,
                ds(&[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
            ),
            (tags::PIXEL_SPACING, ds(&[0.9375, 0.8])),
        ];
        for (tag, v) in geometry {
            obj.put(DataElement::new(tag, VR::DS, v));
        }
    }
    let px: Vec<u16> = (0..6).map(|j| 100 * n + j).collect();
    obj.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(px.into()),
    ));
    let meta = FileMetaTableBuilder::new()
        .transfer_syntax(EXPLICIT_LE)
        .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.4")
        .media_storage_sop_instance_uid(format!("1.2.3.{n}"));
    let path = dir.join(format!("s{n}.dcm"));
    obj.with_meta(meta).unwrap().write_to_file(&path).unwrap();
    path.to_string_lossy().into_owned()
}

fn plan(mode: Mode) -> PrecisionPlan {
    PrecisionPlan::new(mode, None).unwrap()
}

#[test]
fn a_positioned_series_is_one_volume_in_the_plans_float_dtype() {
    let d = scratch("udicom_series");
    for n in 1..=3 {
        slice(&d, n, Some(2.0 * f64::from(n)));
    }
    let want: Vec<f64> = (1..=3u16)
        .flat_map(|n| (0..6).map(move |j| f64::from(100 * n + j)))
        .collect();
    let dir = d.to_string_lossy().into_owned();
    let (a, affine) = volume(&dir, None, &plan(Mode::Header)).unwrap();
    assert_eq!(a.shape(), [1, 3, 2, 3]);
    let got: Vec<f64> = a
        .view::<f32>()
        .unwrap()
        .iter()
        .map(|&v| f64::from(v))
        .collect();
    assert_eq!(got, want);
    assert!(affine.iter().flatten().all(|v| v.is_finite()));
    let (a, _) = volume(&dir, None, &plan(Mode::Double)).unwrap();
    assert_eq!(a.view::<f64>().unwrap(), want.as_slice());
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn missing_corrupt_unpositioned_and_sliced_reads_raise() {
    let d = scratch("udicom_refuse");
    let p = plan(Mode::Header);
    let missing = d.join("nope.dcm").to_string_lossy().into_owned();
    assert!(volume(&missing, None, &p).is_err());
    let corrupt = d.join("bad.dcm");
    std::fs::write(&corrupt, b"DICM but not really").unwrap();
    assert!(volume(&corrupt.to_string_lossy(), None, &p).is_err());
    let one = slice(&d, 1, None);
    let Err(Error::Unsupported(m)) = volume(&one, None, &p) else {
        panic!("an unpositioned file must be refused")
    };
    assert!(m.contains("has no affine") && m.contains("s1.dcm"), "{m}");
    let series = d.join("series");
    std::fs::create_dir_all(&series).unwrap();
    for n in 1..=2 {
        slice(&series, n, Some(f64::from(n)));
    }
    let sliced = volume(&series.to_string_lossy(), Some(1), &p);
    assert!(matches!(sliced, Err(Error::Value(m)) if m.contains("no Ellipsis")));
    std::fs::remove_dir_all(&d).unwrap();
}
