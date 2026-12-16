use super::*;

#[test]
fn both_byte_orders_parse_to_the_same_header() {
    for be in [false, true] {
        let h = header1(&[4, 5, 6], 4, be, |h, be| {
            set_f32(h, 80, 2.5, be);
            set_f32(h, 112, 0.5, be);
            set_f32(h, 116, -3.0, be);
            set_i16(h, 254, 2, be);
            set_f32(h, 280, 7.0, be);
        });
        let p = parse_header(&h).unwrap();
        assert_eq!(p.big_endian, be);
        assert_eq!(
            (p.version, p.dims.clone(), p.dtype),
            (1, vec![4, 5, 6], DType::I16)
        );
        assert_eq!((p.pixdim[1], p.vox_offset), (2.5, 352));
        assert_eq!(p.scaling().unwrap(), Some((0.5, -3.0)));
        assert_eq!((p.sform_code, p.affine().unwrap()[0][0]), (2, 7.0));
    }
}

#[test]
fn load_time_fixes_match_nibabel() {
    let h = header1(&[2, 3, 4], 4, false, |h, be| {
        set_f32(h, 76, 0.0, be); // qfac 0 -> 1
        set_f32(h, 80, -2.0, be); // negative -> abs
        set_f32(h, 84, 0.0, be); // zero -> 1
        set_i16(h, 252, 6, be); // unknown qform code -> 0
        set_i16(h, 254, -1, be); // unknown sform code -> 0
    });
    let p = parse_header(&h).unwrap();
    assert_eq!(&p.pixdim[..4], &[1.0, 2.0, 1.0, 1.0]);
    assert_eq!((p.qform_code, p.sform_code), (0, 0));
    assert_eq!(p.spacing(), vec![2.0, 1.0, 1.0]);
    // Base affine: x flipped, origin at the volume centre.
    let a = p.affine().unwrap();
    assert_eq!(a[0], [-2.0, 0.0, 0.0, 1.0]);
    assert_eq!(a[2], [0.0, 0.0, 1.0, -1.5]);
}

#[test]
fn scaling_follows_nibabel_rules() {
    let with = |s: f32, i: f32| {
        let h = header1(&[2], 4, false, |h, be| {
            set_f32(h, 112, s, be);
            set_f32(h, 116, i, be);
        });
        parse_header(&h).unwrap().scaling()
    };
    assert_eq!(with(0.0, 5.0).unwrap(), None);
    assert_eq!(with(f32::NAN, 5.0).unwrap(), None);
    assert_eq!(with(f32::INFINITY, 5.0).unwrap(), None);
    assert_eq!(with(1.0, 0.0).unwrap(), None);
    assert_eq!(with(1.0, 5.0).unwrap(), Some((1.0, 5.0)));
    assert!(with(2.0, f32::NAN).is_err());
}

#[test]
fn unsupported_inputs_raise_with_the_reason() {
    let msg = |b: Vec<u8>| parse_header(&b).unwrap_err().to_string();
    assert!(msg(header1(&[2], 2048, false, |_, _| ())).contains("complex256"));
    assert!(msg(header1(&[2], 128, false, |_, _| ())).contains("datatype code 128"));
    let mut pair = header1(&[2], 4, false, |_, _| ());
    pair[344..348].copy_from_slice(b"ni1\0");
    assert!(msg(pair).contains("pairs"));
    assert!(msg(header1(&[2], 4, false, |h, be| set_f32(h, 108, 0.0, be))).contains("vox_offset"));
    assert!(msg(vec![0u8; 400]).contains("sizeof_hdr"));
}
