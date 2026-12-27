//! The `dicom` route's `volume` against a scalar reference: a positioned series, whole and by slice,
//! as `(1, X, Y, Z)` in the plan's float dtype with its RAS affine; the map directories' `image` in
//! the reader's order; and the refusals (missing, corrupt, no place in space).

use super::super::core::error::{Error, Result};
use super::super::core::geometry::Affine;
use super::super::sample::Array;
use super::super::sample::precision::{Mode, PrecisionPlan};
use super::tests_files::scratch;
use super::universal_dicom::{image, volume};
use super::universal_image::Pick;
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

fn read(path: &str, slice: Option<i64>, p: &PrecisionPlan) -> Result<(Array<'static>, Affine)> {
    let pick = Pick {
        path,
        volume: None,
        slice,
    };
    volume(&pick, p)
}

/// Column `x`, row `y` of the slice of instance `n`.
fn sample(x: usize, y: usize, n: usize) -> f64 {
    (100 * n + 3 * y + x) as f64
}

#[test]
fn a_series_is_x_y_z_with_a_ras_affine_that_places_each_voxel() {
    let d = scratch("udicom_series");
    for n in 1..=3 {
        slice(&d, n, Some(2.0 * f64::from(n)));
    }
    let dir = d.to_string_lossy().into_owned();
    let (a, affine) = read(&dir, None, &plan(Mode::Header)).unwrap();
    assert_eq!(a.shape(), [1, 3, 2, 3]);
    let got = a.view::<f32>().unwrap();
    for (x, y, z) in (0..3).flat_map(|x| (0..2).flat_map(move |y| (0..3).map(move |z| (x, y, z)))) {
        let v = f64::from(got[(x * 2 + y) * 3 + z]);
        assert_eq!(v, sample(x, y, z + 1), "({x}, {y}, {z})");
    }
    // LPS (-12.5, 3.25, 2) is RAS (12.5, -3.25, 2); a column is 0.8 mm left, a row 0.9375 mm back.
    let want = [
        [-0.8, 0.0, 0.0, 12.5],
        [0.0, -0.9375, 0.0, -3.25],
        [0.0, 0.0, 2.0, 2.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for (g, w) in affine.iter().flatten().zip(want.iter().flatten()) {
        assert!((g - w).abs() < 1e-9, "{affine:?}");
    }
    let (one, same) = read(&dir, Some(1), &plan(Mode::Double)).unwrap();
    assert_eq!((one.shape(), same), (&[1, 3, 2, 1][..], affine));
    let one = one.view::<f64>().unwrap();
    for (x, y) in (0..3).flat_map(|x| (0..2).map(move |y| (x, y))) {
        assert_eq!(one[x * 2 + y], sample(x, y, 2));
    }
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn the_map_directories_keep_the_readers_order() {
    let d = scratch("udicom_maps");
    for n in 1..=3 {
        slice(&d, n, Some(2.0 * f64::from(n)));
    }
    let a = image(&d.to_string_lossy(), &plan(Mode::Double)).unwrap();
    let want: Vec<f64> = (1..=3u16)
        .flat_map(|n| (0..6).map(move |j| f64::from(100 * n + j)))
        .collect();
    assert_eq!(
        (a.shape(), a.view::<f64>().unwrap()),
        (&[1, 3, 2, 3][..], &want[..])
    );
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn missing_corrupt_and_unpositioned_reads_raise() {
    let d = scratch("udicom_refuse");
    let p = plan(Mode::Header);
    let missing = d.join("nope.dcm").to_string_lossy().into_owned();
    assert!(read(&missing, None, &p).is_err());
    let corrupt = d.join("bad.dcm");
    std::fs::write(&corrupt, b"DICM but not really").unwrap();
    assert!(read(&corrupt.to_string_lossy(), None, &p).is_err());
    let one = slice(&d, 1, None);
    for k in [None, Some(0)] {
        let Err(Error::Unsupported(m)) = read(&one, k, &p) else {
            panic!("an unpositioned file must be refused")
        };
        assert!(
            m.contains("without the position") && m.contains("s1.dcm"),
            "{m}"
        );
    }
    std::fs::remove_dir_all(&d).unwrap();
}
