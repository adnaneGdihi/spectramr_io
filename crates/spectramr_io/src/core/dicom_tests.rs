use super::super::dicom::{Error, Header, Kind, NATIVE_SYNTAXES};
use super::super::dicom_geometry::volume;
use super::super::dicom_pixels::{Frame, decode};
use super::super::dicom_tags::Plane;
use super::*;
use dicom_core::value::{DataSetSequence, PrimitiveValue};
use dicom_core::{DataElement, VR};
use dicom_dictionary_std::tags;
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use std::path::PathBuf;

fn header(bits_alloc: u32, bits_stored: u32, signed: bool, ts: &str) -> Header {
    Header {
        bits_alloc,
        bits_stored,
        signed,
        ts: ts.into(),
        rows: 1,
        cols: 2,
        frames: 1,
        ..Header::default()
    }
}

#[test]
fn twelve_bit_samples_are_masked_or_sign_extended() {
    // pydicom 3 gives [[-1, -2043]] signed and [[15, 4095]] unsigned for these words.
    let le = |w: [u16; 2]| w.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>();
    let mut s = [0i16; 2];
    decode(
        &header(16, 12, true, NATIVE_SYNTAXES[1]),
        Frame::Bytes(&le([0x0FFF, 0xF805])),
        None,
        &mut s,
    );
    assert_eq!(s, [-1, -2043]);
    let mut u = [0u16; 2];
    decode(
        &header(16, 12, false, NATIVE_SYNTAXES[0]),
        Frame::Bytes(&le([0xF00F, 0x0FFF])),
        None,
        &mut u,
    );
    assert_eq!(u, [15, 4095]);
    let be: Vec<u8> = [300u16, 65535]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    decode(
        &header(16, 16, false, NATIVE_SYNTAXES[2]),
        Frame::Bytes(&be),
        None,
        &mut u,
    );
    assert_eq!(u, [300, 65535]);
    // OW words arrive in host order whatever the file's byte order.
    decode(
        &header(16, 12, true, NATIVE_SYNTAXES[2]),
        Frame::Words(&[0x0FFF, 0xF805]),
        None,
        &mut s,
    );
    assert_eq!(s, [-1, -2043]);
}

#[test]
fn rescale_is_two_roundings_in_float64() {
    let h = header(16, 16, true, NATIVE_SYNTAXES[1]);
    let mut out = [0f64; 2];
    decode(
        &h,
        Frame::Bytes(&[7, 0, 0xFF, 0xFF]),
        Some((0.1, -1024.0)),
        &mut out,
    );
    assert_eq!(out, [7.0 * 0.1 + -1024.0, -0.1 + -1024.0]);
    decode(&h, Frame::Bytes(&[7, 0, 0xFF, 0xFF]), None, &mut out);
    assert_eq!(out, [7.0, -1.0]);
}

#[test]
fn rescale_in_float32_rounds_after_each_float32_op() {
    let h = header(16, 16, true, NATIVE_SYNTAXES[1]);
    let mut out = [0f32; 2];
    decode(
        &h,
        Frame::Bytes(&[1, 0, 0xFF, 0xFF]),
        Some((0.1, -0.3)),
        &mut out,
    );
    let (s, i) = (0.1f32, -0.3f32);
    assert_eq!(out, [s + i, -s + i]);
    // Not the float64 result cast once: the recipes differ on x = 1 (-0.20000002 vs -0.2).
    assert_ne!(out[0], (0.1f64 + -0.3) as f32);
    decode(&h, Frame::Bytes(&[1, 0, 0xFF, 0xFF]), None, &mut out);
    assert_eq!(out, [1.0, -1.0]);
}

fn slice_at(z: f64, instance: i64) -> Header {
    let mut h = header(16, 16, false, NATIVE_SYNTAXES[1]);
    h.instance = Some(instance);
    h.src = Source::file(format!("f{instance}.dcm"));
    h.planes = vec![Plane {
        ipp: Some([-10.0, 5.0, z]),
        iop: Some([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
        ps: Some([0.5, 0.75]),
        rescale: None,
    }]
    .into();
    h.acqs = vec![Default::default()].into();
    h
}

#[test]
fn axial_stack_orders_by_position_and_measures_the_gap() {
    // InstanceNumber runs against +z; the volume still ascends along row x col = +z.
    let files = [slice_at(8.0, 1), slice_at(2.0, 3), slice_at(5.0, 2)];
    let v = volume(&files, None, true).unwrap();
    let order: Vec<usize> = v.slices.iter().map(|s| s.file).collect();
    assert_eq!(order, [1, 2, 0]);
    let want = [
        [0.0, 0.75, 0.0, -10.0],
        [0.5, 0.0, 0.0, 5.0],
        [0.0, 0.0, 3.0, 2.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    assert_eq!(
        (v.affine, v.spacing),
        (Some(want), Some((0.5, 0.75, Some(3.0))))
    );
    // One slice has no gap: SliceThickness, else no slice spacing and no affine.
    let mut one = slice_at(2.0, 1);
    assert_eq!(
        volume(std::slice::from_ref(&one), None, false)
            .unwrap()
            .spacing,
        Some((0.5, 0.75, None))
    );
    one.thickness = Some(1.5);
    assert_eq!(
        volume(&[one], None, false).unwrap().spacing,
        Some((0.5, 0.75, Some(1.5)))
    );
    let uneven = [slice_at(0.0, 1), slice_at(3.0, 2), slice_at(7.0, 3)];
    assert!(
        matches!(volume(&uneven, None, true), Err(Error::Value(m)) if m.contains("not uniform"))
    );
    let nan = [slice_at(0.0, 1), slice_at(f64::NAN, 2)];
    assert!(volume(&nan, None, true).is_err());
}

pub(crate) fn write(dir: &std::path::Path, name: &str, instance: Option<i32>, ts: &str) -> PathBuf {
    let mut obj = InMemDicomObject::new_empty();
    let us = |v: u16| PrimitiveValue::from(v);
    obj.put(DataElement::new(tags::ROWS, VR::US, us(2)));
    obj.put(DataElement::new(tags::COLUMNS, VR::US, us(3)));
    obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, us(16)));
    obj.put(DataElement::new(tags::BITS_STORED, VR::US, us(16)));
    obj.put(DataElement::new(tags::HIGH_BIT, VR::US, us(15)));
    obj.put(DataElement::new(tags::PIXEL_REPRESENTATION, VR::US, us(0)));
    obj.put(DataElement::new(tags::SAMPLES_PER_PIXEL, VR::US, us(1)));
    if let Some(i) = instance {
        obj.put(DataElement::new(
            tags::INSTANCE_NUMBER,
            VR::IS,
            PrimitiveValue::from(i.to_string()),
        ));
    }
    let base = instance.unwrap_or(0) as u16 * 100;
    let px: Vec<u16> = (0..6).map(|k| base + k).collect();
    obj.put(DataElement::new(
        tags::PIXEL_DATA,
        VR::OW,
        PrimitiveValue::U16(px.into()),
    ));
    let meta = FileMetaTableBuilder::new()
        .transfer_syntax(ts)
        .media_storage_sop_class_uid("1.2.840.10008.5.1.4.1.1.4")
        .media_storage_sop_instance_uid(format!("1.2.3.{base}"));
    let path = dir.join(name);
    obj.with_meta(meta).unwrap().write_to_file(&path).unwrap();
    path
}

pub(crate) fn scratch(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("spectramr_dicom_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

#[test]
fn series_orders_by_instance_number_and_decodes_each_syntax() {
    let d = scratch("order");
    write(&d, "a.dcm", Some(3), NATIVE_SYNTAXES[0]);
    write(&d, "b.dcm", Some(1), NATIVE_SYNTAXES[1]);
    write(&d, "c.dcm", Some(2), NATIVE_SYNTAXES[2]);
    std::fs::write(d.join("notes.txt"), b"not dicom").unwrap();
    let p = plan(&Source::file(&d), &[], None, false, true).unwrap();
    assert_eq!(p.out_shape, vec![3, 2, 3]);
    assert_eq!(p.out, OutKind::Raw(Kind(2, false)));
    let mut out = vec![0u16; 18];
    fill(&p, &mut out).unwrap();
    let want: Vec<u16> = [100u16, 200, 300]
        .iter()
        .flat_map(|b| (0..6).map(move |k| b + k))
        .collect();
    assert_eq!(out, want);
    let one = plan(
        &Source::file(&d),
        &[Ax::Int(-1), Ax::Int(1)],
        None,
        false,
        true,
    )
    .unwrap();
    assert_eq!(one.out_shape, vec![3]);
    let mut row = vec![0u16; 3];
    fill(&one, &mut row).unwrap();
    assert_eq!(row, [303, 304, 305]);
    assert!(matches!(
        plan(&Source::file(&d), &[Ax::Ellipsis], None, false, true),
        Err(Error::Value(_))
    ));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn missing_or_duplicate_instance_number_raises_naming_the_file() {
    let d = scratch("missing");
    write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    write(&d, "nonum.dcm", None, NATIVE_SYNTAXES[1]);
    let Err(Error::Value(m)) = plan(&Source::file(&d), &[], None, false, true) else {
        panic!("must raise")
    };
    assert!(
        m.contains("nonum.dcm") && m.contains("InstanceNumber missing"),
        "{m}"
    );
    std::fs::remove_file(d.join("nonum.dcm")).unwrap();
    write(&d, "dup.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let Err(Error::Value(m)) = plan(&Source::file(&d), &[], None, false, true) else {
        panic!("must raise")
    };
    assert!(m.contains("share InstanceNumber"), "{m}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn compressed_syntax_raises_with_its_uid() {
    let d = scratch("ts");
    let f = write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let Err(Error::Value(m)) = super::super::dicom::check_syntax(&f, "1.2.840.10008.1.2.4.50")
    else {
        panic!("must raise")
    };
    assert!(
        m.contains("1.2.840.10008.1.2.4.50") && m.contains("a.dcm"),
        "{m}"
    );
    std::fs::remove_dir_all(&d).unwrap();
}

/// `write` with one element's value replaced by an IS/US string as a corrupt file stores it.
pub(super) fn write_with(
    dir: &std::path::Path,
    name: &str,
    tag: dicom_core::Tag,
    vr: VR,
    v: &str,
) -> PathBuf {
    let path = write(dir, name, Some(1), NATIVE_SYNTAXES[1]);
    let mut obj = dicom_object::open_file(&path).unwrap();
    obj.put(DataElement::new(tag, vr, PrimitiveValue::from(v)));
    obj.write_to_file(&path).unwrap();
    path
}

#[test]
fn header_counts_must_be_integers_the_file_can_hold() {
    let dir = scratch("counts");
    let frames = tags::NUMBER_OF_FRAMES;
    for v in ["1e300", "inf", "1.5", "-1", "4294967296"] {
        let p = write_with(&dir, "f.dcm", frames, VR::IS, v);
        let err = read_header(&Source::file(&p), false).expect_err("must raise");
        assert!(
            matches!(err, Error::Value(ref m) if m.contains("not an integer")),
            "{v}: {err:?}"
        );
    }
    // Finite and integral, but too many frames of 2x3 uint16 for the file: refused before the
    // per-frame planes are sized, with and without functional groups.
    for v in ["1000", "4294967295"] {
        let p = write_with(&dir, "g.dcm", frames, VR::IS, v);
        let err = read_header(&Source::file(&p), false).expect_err("must raise");
        assert!(
            matches!(err, Error::Value(ref m) if m.contains("exceeds the file")),
            "{v}: {err:?}"
        );
        let mut obj = dicom_object::open_file(&p).unwrap();
        let empty = DataSetSequence::from(vec![InMemDicomObject::new_empty()]);
        obj.put(DataElement::new(
            tags::SHARED_FUNCTIONAL_GROUPS_SEQUENCE,
            VR::SQ,
            empty,
        ));
        obj.write_to_file(&p).unwrap();
        let err = read_header(&Source::file(&p), false).expect_err("must raise");
        assert!(
            matches!(err, Error::Value(ref m) if m.contains("exceeds the file")),
            "{v} with groups: {err:?}"
        );
    }
    let p = write_with(&dir, "h.dcm", frames, VR::IS, "1");
    let h = read_header(&Source::file(&p), false).unwrap();
    assert_eq!((h.frames, h.rows, h.cols), (1, 2, 3));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_zero_dimension_cannot_hide_a_frame_count_from_the_size_bound() {
    // Rows = 0 made Rows x Columns x frames x bytes = 0, so 4294967295 frames passed the bound
    // and the per-frame planes were sized from them (about 580 GB).
    let dir = scratch("zero_dims");
    for (tag, name) in [
        (tags::ROWS, "Rows x Columns"),
        (tags::COLUMNS, "Rows x Columns"),
        (tags::BITS_ALLOCATED, "BitsAllocated"),
    ] {
        let p = write_with(&dir, "z.dcm", tags::NUMBER_OF_FRAMES, VR::IS, "4294967295");
        let mut obj = dicom_object::open_file(&p).unwrap();
        obj.put(DataElement::new(tag, VR::US, PrimitiveValue::from(0u16)));
        obj.write_to_file(&p).unwrap();
        let err = read_header(&Source::file(&p), false).expect_err("must raise");
        assert!(
            matches!(err, Error::Value(ref m) if m.contains(name)),
            "{tag}: {err:?}"
        );
    }
    std::fs::remove_dir_all(&dir).unwrap();
}
