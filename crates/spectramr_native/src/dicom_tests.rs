use super::super::dicom::{Ax, Error, Header, Kind, NATIVE_SYNTAXES};
use super::super::dicom_pixels::{decode, gather};
use super::*;
use dicom_core::value::PrimitiveValue;
use dicom_core::{DataElement, VR};
use dicom_dictionary_std::tags;
use dicom_object::{FileMetaTableBuilder, InMemDicomObject};
use std::path::PathBuf;

fn sl(a: Option<isize>, b: Option<isize>, c: Option<isize>) -> Ax {
    Ax::Slice(a, b, c)
}

#[test]
fn slices_match_python_range_semantics() {
    // Expected values are `list(range(10))[s]` in CPython.
    let cases: [(Ax, Vec<usize>); 7] = [
        (sl(None, None, None), (0..10).collect()),
        (sl(Some(2), Some(-3), None), vec![2, 3, 4, 5, 6]),
        (sl(None, None, Some(-1)), (0..10).rev().collect()),
        (sl(Some(-2), Some(-20), Some(-3)), vec![8, 5, 2]),
        (sl(Some(20), None, None), vec![]),
        (sl(Some(-20), Some(3), Some(2)), vec![0, 2]),
        (sl(Some(8), Some(2), Some(1)), vec![]),
    ];
    for (ax, want) in cases {
        assert_eq!(resolve(&[ax], &[10]).unwrap()[0].idx, want, "{ax:?}");
    }
    assert!(matches!(
        resolve(&[sl(None, None, Some(0))], &[10]),
        Err(Error::Value(_))
    ));
}

#[test]
fn ints_drop_axes_and_out_of_range_raises_index_error() {
    let d = resolve(&[Ax::Int(-1), sl(Some(1), None, None)], &[4, 3, 2]).unwrap();
    assert_eq!(
        d[0],
        Dim {
            idx: vec![3],
            keep: false
        }
    );
    assert_eq!(d[1].idx, vec![1, 2]);
    assert_eq!(d[2].idx, vec![0, 1]);
    assert!(matches!(resolve(&[Ax::Int(4)], &[4]), Err(Error::Index(_))));
    assert!(matches!(
        resolve(&[Ax::Int(-5)], &[4]),
        Err(Error::Index(_))
    ));
    let three = [Ax::Int(0), Ax::Int(0), Ax::Int(0)];
    assert!(matches!(resolve(&three, &[4, 4]), Err(Error::Index(_))));
}

#[test]
fn trailing_ellipsis_after_every_axis_expands_to_nothing() {
    let d = resolve(&[Ax::Int(0), Ax::Int(0), Ax::Ellipsis], &[3, 4]).unwrap();
    assert_eq!(d.len(), 2);
    assert!(d.iter().all(|d| !d.keep && d.idx == [0]));
    let d = resolve(&[sl(None, None, None), Ax::Ellipsis], &[3]).unwrap();
    assert_eq!(d[0].idx, [0, 1, 2]);
}

#[test]
fn a_step_past_isize_max_stops_after_one_index() {
    let d = resolve(&[sl(Some(1), None, Some(isize::MAX))], &[5]).unwrap();
    assert_eq!(d[0].idx, [1]);
    let d = resolve(&[sl(Some(3), None, Some(isize::MIN))], &[5]).unwrap();
    assert_eq!(d[0].idx, [3]);
}

#[test]
fn ellipsis_expands_once() {
    let d = resolve(&[Ax::Ellipsis, Ax::Int(1)], &[2, 3, 4]).unwrap();
    assert_eq!(
        d.iter().map(|d| d.idx.len()).collect::<Vec<_>>(),
        vec![2, 3, 1]
    );
    assert!(!d[2].keep);
    assert!(matches!(
        resolve(&[Ax::Ellipsis, Ax::Ellipsis], &[2]),
        Err(Error::Index(_))
    ));
}

#[test]
fn gather_picks_and_reverses() {
    let src: Vec<u16> = (0..12).collect(); // shape (3, 4)
    let dims = resolve(&[sl(None, None, Some(-1)), Ax::Int(1)], &[3, 4]).unwrap();
    let mut dst = [0u16; 3];
    gather(&src, &[3, 4], &dims, &mut dst);
    assert_eq!(dst, [9, 5, 1]);
}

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
        &le([0x0FFF, 0xF805]),
        &mut s,
    );
    assert_eq!(s, [-1, -2043]);
    let mut u = [0u16; 2];
    decode(
        &header(16, 12, false, NATIVE_SYNTAXES[0]),
        &le([0xF00F, 0x0FFF]),
        &mut u,
    );
    assert_eq!(u, [15, 4095]);
    let be: Vec<u8> = [300u16, 65535]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    decode(&header(16, 16, false, NATIVE_SYNTAXES[2]), &be, &mut u);
    assert_eq!(u, [300, 65535]);
}

#[test]
fn rescale_is_two_roundings_in_float64() {
    let mut h = header(16, 16, true, NATIVE_SYNTAXES[1]);
    h.slope = Some(0.1);
    h.inter = Some(-1024.0);
    let mut out = [0f64; 2];
    decode(&h, &[7, 0, 0xFF, 0xFF], &mut out);
    assert_eq!(out, [7.0 * 0.1 + -1024.0, -0.1 + -1024.0]);
    h.inter = None; // pydicom needs both tags; one alone leaves the samples raw
    decode(&h, &[7, 0, 0xFF, 0xFF], &mut out);
    assert_eq!(out, [7.0, -1.0]);
}

#[test]
fn axial_geometry_and_missing_slice_spacing() {
    let mut h = header(16, 16, false, NATIVE_SYNTAXES[1]);
    h.iop = Some(vec![1.0, 0.0, 0.0, 0.0, 1.0, 0.0]);
    h.ipp = Some(vec![-10.0, 5.0, 2.0]);
    h.pixel_spacing = Some(vec![0.5, 0.75]);
    assert_eq!(geometry(&h, None), (None, Some((0.5, 0.75, None))));
    let (a, s) = geometry(&h, Some(3.0));
    let want = [
        [0.0, 0.75, 0.0, -10.0],
        [0.5, 0.0, 0.0, 5.0],
        [0.0, 0.0, 3.0, 2.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    assert_eq!((a, s), (Some(want), Some((0.5, 0.75, Some(3.0)))));
    h.pixel_spacing = None;
    assert_eq!(geometry(&h, Some(3.0)), (None, None));
}

fn write(dir: &std::path::Path, name: &str, instance: Option<i32>, ts: &str) -> PathBuf {
    let mut obj = InMemDicomObject::new_empty();
    let us = |v: u16| PrimitiveValue::from(v);
    obj.put(DataElement::new(tags::ROWS, VR::US, us(2)));
    obj.put(DataElement::new(tags::COLUMNS, VR::US, us(3)));
    obj.put(DataElement::new(tags::BITS_ALLOCATED, VR::US, us(16)));
    obj.put(DataElement::new(tags::BITS_STORED, VR::US, us(16)));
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

fn scratch(tag: &str) -> PathBuf {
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
    let p = plan(&d, &[]).unwrap();
    assert_eq!(p.out_shape, vec![3, 2, 3]);
    assert_eq!(p.out, OutKind::Raw(Kind(2, false)));
    let mut out = vec![0u16; 18];
    fill(&p, &mut out).unwrap();
    let want: Vec<u16> = [100u16, 200, 300]
        .iter()
        .flat_map(|b| (0..6).map(move |k| b + k))
        .collect();
    assert_eq!(out, want);
    let one = plan(&d, &[Ax::Int(-1), Ax::Int(1)]).unwrap();
    assert_eq!(one.out_shape, vec![3]);
    let mut row = vec![0u16; 3];
    fill(&one, &mut row).unwrap();
    assert_eq!(row, [303, 304, 305]);
    assert!(matches!(plan(&d, &[Ax::Ellipsis]), Err(Error::Value(_))));
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn missing_or_duplicate_instance_number_raises_naming_the_file() {
    let d = scratch("missing");
    write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    write(&d, "nonum.dcm", None, NATIVE_SYNTAXES[1]);
    let Err(Error::Value(m)) = plan(&d, &[]) else {
        panic!("must raise")
    };
    assert!(
        m.contains("nonum.dcm") && m.contains("InstanceNumber missing"),
        "{m}"
    );
    std::fs::remove_file(d.join("nonum.dcm")).unwrap();
    write(&d, "dup.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let Err(Error::Value(m)) = plan(&d, &[]) else {
        panic!("must raise")
    };
    assert!(m.contains("duplicate InstanceNumber"), "{m}");
    std::fs::remove_dir_all(&d).unwrap();
}

#[test]
fn compressed_syntax_raises_with_its_uid() {
    let d = scratch("ts");
    let f = write(&d, "a.dcm", Some(1), NATIVE_SYNTAXES[1]);
    let mut h = super::super::dicom::read_header(&f).unwrap();
    h.ts = "1.2.840.10008.1.2.4.50".into();
    let Err(Error::Value(m)) = super::super::dicom::check_syntax(&h) else {
        panic!("must raise")
    };
    assert!(
        m.contains("1.2.840.10008.1.2.4.50") && m.contains("a.dcm"),
        "{m}"
    );
    std::fs::remove_dir_all(&d).unwrap();
}

/// `write` with one element's value replaced by an IS/US string as a corrupt file stores it.
fn write_with(dir: &std::path::Path, name: &str, tag: dicom_core::Tag, vr: VR, v: &str) -> PathBuf {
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
        let err = read_header(&p).expect_err("must raise");
        assert!(
            matches!(err, Error::Value(ref m) if m.contains("not an integer")),
            "{v}: {err:?}"
        );
    }
    // Finite and integral, but 1000 frames of 2x3 uint16 do not fit in the file.
    let p = write_with(&dir, "g.dcm", frames, VR::IS, "1000");
    let err = read_header(&p).expect_err("must raise");
    assert!(
        matches!(err, Error::Value(ref m) if m.contains("exceeds the file")),
        "{err:?}"
    );
    let p = write_with(&dir, "h.dcm", frames, VR::IS, "1");
    assert_eq!(read_header(&p).unwrap().shape(), vec![2, 3]);
    std::fs::remove_dir_all(&dir).unwrap();
}
