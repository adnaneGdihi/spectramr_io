use super::*;
use crate::core::nifti::parse_pair_header;

const AFF: Affine = [
    [0.0, -1.5, 0.0, 10.0],
    [2.0, 0.0, 0.0, -3.0],
    [0.0, 0.0, 3.0, 1.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn spec<'a>(dtype: DType, shape: &'a [usize], affine: &'a Affine) -> Spec<'a> {
    Spec {
        dtype,
        shape,
        affine,
        zooms: None,
        units: None,
        recipe: Recipe::Image,
    }
}

#[test]
fn header_reads_back_through_the_reader() {
    let h = header(&spec(DType::F32, &[2, 3, 4], &AFF)).unwrap();
    let r = parse_header(&h).unwrap();
    assert_eq!(r.dims, [2, 3, 4]);
    assert_eq!(r.dtype, DType::F32);
    assert_eq!((r.sform_raw, r.qform_raw), (2, 0));
    assert_eq!(&r.pixdim[..4], &[1.0, 2.0, 1.5, 3.0]);
    assert_eq!(r.affine().unwrap(), AFF);
    assert_eq!(r.vox_offset, 352);
    assert!((r.quatern[2] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-7);
}

#[test]
fn nibabel_refusals_are_kept() {
    let eye: Affine = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    for d in [DType::Bool, DType::F16, DType::BF16, DType::I64, DType::U64] {
        let e = header(&spec(d, &[2], &eye)).unwrap_err().to_string();
        assert!(e.contains(d.name()), "{e}");
    }
    assert!(header(&spec(DType::F32, &[1; 8], &eye)).is_err());
    assert!(header(&spec(DType::F32, &[40000], &eye)).is_err());
    let mut s = spec(DType::F32, &[2, 3], &eye);
    s.zooms = Some(&[1.0]);
    assert!(header(&s).is_err());
    s.zooms = Some(&[1.0, -1.0]);
    assert!(header(&s).is_err());
    s.zooms = None;
    s.units = Some("sec");
    assert!(header(&s).unwrap_err().to_string().contains("sec"));
    let mut flat = eye;
    flat[0][0] = 0.0;
    assert!(header(&spec(DType::F32, &[2], &flat)).is_err());
}

#[test]
fn scanner_recipe_keeps_the_qform_only_when_it_reads_back_allclose() {
    let perm: Affine = [
        [-1.0, 0.0, 0.0, 5.0],
        [0.0, 0.0, 2.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut s = spec(DType::F32, &[2, 3, 4, 1, 2], &perm);
    s.recipe = Recipe::Scanner { vector: true };
    let r = parse_header(&header(&s).unwrap()).unwrap();
    assert_eq!((r.qform_raw, r.sform_raw, r.intent_code), (1, 0, 1007));
    // nibabel's update_header drops the qform recipe when the f32 quaternion misses allclose:
    // a shear, and also AFF's 90-degree turn (R[0][0] reads back as 6.8e-8 > atol 1e-8).
    let mut sheared = perm;
    sheared[0][2] = 0.7;
    for a in [&sheared, &AFF] {
        s.affine = a;
        let r = parse_header(&header(&s).unwrap()).unwrap();
        assert_eq!((r.qform_raw, r.sform_raw), (0, 2));
    }
}

#[test]
fn voxels_go_out_in_fortran_order_and_native_endian() {
    let data: Vec<u8> = (0u8..6).collect();
    let eye: Affine = std::array::from_fn(|i| std::array::from_fn(|j| f64::from(i == j)));
    let v = View::contiguous(&data, vec![2, 3], 1).unwrap();
    let mut out = Vec::new();
    write(&mut out, &v, false, &spec(DType::U8, &[2, 3], &eye)).unwrap();
    assert_eq!(&out[HEADER_LEN..], &[0, 3, 1, 4, 2, 5]);
    let be: Vec<u8> = [1u16, 2].iter().flat_map(|x| x.to_be_bytes()).collect();
    let v = View::contiguous(&be, vec![2], 2).unwrap();
    let mut out = Vec::new();
    write(&mut out, &v, true, &spec(DType::U16, &[2], &eye)).unwrap();
    assert_eq!(&out[HEADER_LEN..], &[1, 0, 2, 0]);
}

#[test]
fn pair_header_is_the_single_header_with_ni1_magic_and_no_offset() {
    let s = spec(DType::F32, &[2, 3, 4], &AFF);
    let single = header(&s).unwrap();
    let pair = pair_header(&s).unwrap();
    assert_eq!(&pair[344..348], b"ni1\0");
    assert_eq!(&pair[108..112], &0.0f32.to_le_bytes());
    let differ: Vec<usize> = (0..348).filter(|&k| pair[k] != single[k]).collect();
    assert_eq!(differ, [110, 111, 345]);
    let r = parse_pair_header(&pair).unwrap();
    assert_eq!((r.dims.clone(), r.vox_offset), (vec![2, 3, 4], 0));
}

#[test]
fn write_pair_splits_header_and_fortran_voxels() {
    let vals: Vec<u8> = (0..24u8).collect();
    let view = View::contiguous(&vals, vec![2, 3, 4], 1).unwrap();
    let (mut hdr, mut img) = (Vec::new(), Vec::new());
    write_pair(
        &mut hdr,
        &mut img,
        &view,
        false,
        &spec(DType::U8, &[2, 3, 4], &AFF),
    )
    .unwrap();
    assert_eq!(hdr.len(), PAIR_HEADER_LEN);
    assert_eq!(img.len(), 24);
    assert_eq!(&img[..3], &[0, 12, 4]);
}
