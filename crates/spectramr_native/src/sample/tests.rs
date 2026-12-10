//! Sample types: construction rules, layouts, geometry, subject semantics, precision plan.

use super::super::core::dtype::DType;
use super::super::core::error::Error;
use super::super::core::half::F16;
use super::super::core::shape::numel;
use super::array::{Array, HELD, PlaneElem, plane_dtype, supported};
use super::geometry::{IDENTITY, orientation, orientation_str, shift, spacing};
use super::image::{Domain, Image, Kind};
use super::layout::{
    PeAxis, TensorLayout, channel_stacked_to_complex, channels_first, complex_to_channel_stacked,
    convert_threads,
};
use super::precision::{Mode, PrecisionPlan, hold_as_pair, paired_keys, rebuild_from_pair};
use super::subject::{Entry, Meta, Subject};
use num_complex::Complex;

fn img(shape: [usize; 4], fill: f32, affine: Option<[[f64; 4]; 4]>) -> Image<'static> {
    let n = shape.iter().product();
    Image::new(
        Array::owned(&shape, vec![fill; n]).unwrap(),
        affine,
        Kind::Scalar,
        Domain::Image,
    )
    .unwrap()
}

#[test]
fn arrays_check_shapes_dtypes_and_ownership() {
    assert!(numel(&[usize::MAX, 2], 1).is_err());
    assert!(numel(&[1 << 62], 4).is_err()); // bytes beyond isize::MAX
    assert!(Array::owned(&[2, 3], vec![0f32; 5]).is_err());
    let v = [1.0f32, 2.0, 3.0, 4.0];
    let mut a = Array::borrowed(&[2, 2], &v).unwrap();
    assert!(a.is_borrowed() && a.view::<f64>().is_err() && a.view_mut::<f32>().is_err());
    assert_eq!(
        (a.strides(), a.nbytes(), a.dtype()),
        (vec![2, 1], 16, DType::F32)
    );
    let mut o = a.clone().into_owned();
    o.view_mut::<f32>().unwrap()[0] = 9.0;
    assert_eq!(a.view::<f32>().unwrap()[0], 1.0);
    a = a.reshaped(&[4]).unwrap();
    assert!(a.reshaped(&[3]).is_err());
}

#[test]
fn image_keeps_the_owners_constructor_rules() {
    let three = Array::owned(&[2, 2, 2], vec![0f32; 8]).unwrap();
    assert!(Image::new(three, None, Kind::Scalar, Domain::Image).is_err());
    let u16s = Array::owned(&[1, 2, 1, 1], vec![65535u16, 7]).unwrap();
    let i = Image::new(u16s, None, Kind::Label, Domain::Image).unwrap();
    assert_eq!(
        (i.data().dtype(), i.data().view::<i32>().unwrap()),
        (DType::I32, &[65535, 7][..])
    );
    let real = Array::owned(&[1, 1, 1, 1], vec![0f32]).unwrap();
    assert!(Image::new(real, None, Kind::Scalar, Domain::KSpace).is_err());
    let i = img([3, 4, 5, 1], 0.0, None);
    assert_eq!(
        (i.spatial_shape(), i.num_channels(), i.is_2d(), i.memory()),
        ([4, 5, 1], 3, true, 240)
    );
    assert_eq!(i.orientation().unwrap(), [Some('R'), Some('A'), Some('S')]);
}

#[test]
fn geometry_follows_nibabel_on_flips_permutations_and_degenerate_columns() {
    let mut a = IDENTITY;
    a[0][0] = -2.0; // x flipped, 2 mm
    a[1][1] = 0.0;
    a[1][2] = 3.0; // y and z swapped
    a[2][1] = 1.5;
    a[2][2] = 0.0;
    assert_eq!(spacing(&a), [2.0, 1.5, 3.0]);
    assert_eq!(orientation(&a).unwrap(), [Some('L'), Some('S'), Some('A')]);
    let mut z = IDENTITY;
    z[2][2] = 0.0; // a zero column is dropped
    assert_eq!(orientation(&z).unwrap(), [Some('R'), Some('A'), None]);
    assert_eq!(orientation_str(&a).unwrap(), "LSA");
    assert!(matches!(orientation_str(&z), Err(Error::Type(_))));
    let mut nan = IDENTITY;
    nan[0][0] = f64::NAN;
    assert!(orientation(&nan).is_err());
    let s = shift(&a, [1, -2, 3]);
    assert_eq!([s[0][3], s[1][3], s[2][3]], [-2.0, 9.0, -3.0]);
}

#[test]
fn layouts_round_trip_and_match_the_declared_permutation() {
    let shape = [2usize, 3, 4, 5]; // (C, W, H, D)
    let src: Vec<u32> = (0..120).collect();
    for pe in [PeAxis::W, PeAxis::H] {
        let mut canon = vec![0; 120];
        let cs = convert_threads(
            &src,
            &shape,
            TensorLayout::Tio,
            TensorLayout::Canonical,
            pe,
            &mut canon,
            2,
        )
        .unwrap();
        let (w, h) = if pe == PeAxis::W {
            (cs[2], cs[3])
        } else {
            (cs[3], cs[2])
        };
        assert_eq!((cs[0], cs[1], w, h), (5, 2, 3, 4));
        let mut back = vec![0; 120];
        let bs = convert_threads(
            &canon,
            &cs,
            TensorLayout::Canonical,
            TensorLayout::Tio,
            pe,
            &mut back,
            1,
        )
        .unwrap();
        assert_eq!((bs, &back), (shape.to_vec(), &src));
    }
    assert!(PeAxis::parse("X").is_err());
    let z: Vec<Complex<f32>> = (0..24)
        .map(|i| Complex::new(i as f32, -(i as f32)))
        .collect();
    let mut stacked = vec![0f32; 48];
    let s = complex_to_channel_stacked(&z, &[2, 3, 2, 2], -3, &mut stacked).unwrap();
    assert_eq!(
        (s, &stacked[..6]),
        (vec![2, 6, 2, 2], &[0.0, 1.0, 2.0, 3.0, -0.0, -1.0][..])
    );
    let mut back = vec![Complex::new(0f32, 0.0); 24];
    channel_stacked_to_complex(&stacked, &[2, 6, 2, 2], &mut back).unwrap();
    assert_eq!(back, z);
    assert!(complex_to_channel_stacked(&z, &[2, 3, 2, 2], -2, &mut stacked).is_err());
    assert!(channel_stacked_to_complex(&stacked, &[2, 3, 4, 2], &mut back).is_err());
    assert_eq!(channels_first(&[4, 5]).unwrap().view, [1, 4, 5, 1]);
    assert_eq!(channels_first(&[4, 5, 6, 1, 3]).unwrap().perm, [3, 0, 1, 2]);
    assert!(channels_first(&[4, 5, 6, 2, 3]).is_err() && channels_first(&[4]).is_err());
}

#[test]
fn subjects_need_an_image_keep_order_and_check_consistency() {
    assert!(Subject::new(vec![("age".into(), Entry::Meta(Meta::Int(3)))]).is_err());
    let mut s = Subject::new(vec![
        ("t1".into(), Entry::Image(img([1, 4, 4, 2], 1.0, None))),
        ("id".into(), Entry::Meta(Meta::Str("a".into()))),
        ("seg".into(), Entry::Image(img([2, 4, 4, 2], 0.0, None))),
    ])
    .unwrap();
    s.insert("t1".into(), Entry::Image(img([1, 4, 4, 2], 2.0, None)));
    assert_eq!(s.keys().collect::<Vec<_>>(), ["t1", "id", "seg"]);
    assert_eq!(s.spatial_shape().unwrap(), [4, 4, 2]);
    assert!(matches!(s.shape(), Err(Error::Runtime(_)))); // channels differ: RuntimeError
    let mut a = IDENTITY;
    a[0][0] = 1.0 + 1e-7; // within np.allclose's 1e-6
    s.insert("t2".into(), Entry::Image(img([1, 4, 4, 2], 0.0, Some(a))));
    assert!(s.spacing().is_ok() && s.check_consistent_affine().is_ok());
    a[0][0] = 1.1;
    s.insert("t2".into(), Entry::Image(img([1, 4, 4, 2], 0.0, Some(a))));
    assert!(s.spacing().is_err());
    s.add_stage(
        "Flip",
        vec![("axes".into(), Meta::List(vec![Meta::Int(0)]))],
    );
    assert_eq!(s.history()[0].name, "Flip");
    s.remove("t2").unwrap();
    s.remove("seg").unwrap();
    assert!(s.remove("t1").is_err()); // the last image stays
}

#[test]
fn a_named_plan_is_the_plan_of_its_parsed_names() {
    let named = PrecisionPlan::named("double", Some("torch.float32")).unwrap();
    assert_eq!(
        named,
        PrecisionPlan::new(Mode::Double, Some(DType::F32)).unwrap()
    );
    assert_eq!(
        PrecisionPlan::named("single", None).unwrap(),
        PrecisionPlan::new(Mode::Single, None).unwrap()
    );
    let Err(Error::Value(text)) = PrecisionPlan::named("single", Some("float32")) else {
        panic!("a compute name without the torch prefix must raise")
    };
    assert_eq!(text, "compute dtype \"float32\" is not a torch dtype");
    assert!(PrecisionPlan::named("quarter", None).is_err());
}

#[test]
fn precision_plan_answers_as_the_owner() {
    let half = PrecisionPlan::new(Mode::Half, None).unwrap();
    assert_eq!(
        (
            half.target(DType::F64),
            half.target(DType::C128),
            half.target(DType::I16)
        ),
        (DType::F16, DType::C64, DType::I16)
    );
    assert_eq!(half.as_float(DType::U8).unwrap(), DType::F16);
    assert!(half.as_float(DType::C64).is_err());
    let dbl = PrecisionPlan::new(Mode::Double, Some(DType::F32)).unwrap();
    assert!(
        dbl.casts_down_at_entry()
            && dbl.served(DType::F32) == DType::F32
            && dbl.served(DType::C64) == DType::C64
    );
    assert!(dbl.check(DType::F64, DType::F32, "here").is_err());
    let hdr = PrecisionPlan::new(Mode::Header, None).unwrap();
    assert_eq!(
        (
            hdr.target(DType::F16),
            hdr.float_dtype(DType::I32),
            hdr.coordinate_dtype(DType::F16)
        ),
        (DType::F16, DType::F32, DType::F32)
    );
    assert!(
        PrecisionPlan::new(Mode::Single, Some(DType::F16)).is_err() && Mode::parse("quad").is_err()
    );
    let z: Vec<Complex<f64>> = (0..12)
        .map(|i| Complex::new(i as f64 * 0.1, 1.0 + 2f64.powi(-11) + 2f64.powi(-40)))
        .collect();
    let mut pair = vec![F16::ZERO; 24];
    assert_eq!(
        hold_as_pair(&z, &[2, 3, 2], &mut pair).unwrap(),
        vec![4, 3, 2]
    );
    assert_eq!(pair[6].0, 0x3c00); // imag of channel 0: double rounding -> 1.0
    let mut back = vec![Complex::new(0f32, 0.0); 12];
    assert_eq!(
        rebuild_from_pair(&pair, &[1, 4, 3, 2], &mut back).unwrap(),
        vec![1, 2, 3, 2]
    );
    assert_eq!(back[7], Complex::new(F16::from_f64(0.7).to_f32(), 1.0));
    assert!(rebuild_from_pair(&pair, &[1, 3, 8], &mut back).is_err());
    assert_eq!(
        paired_keys(&["kspace,input", "input,kspace"]).unwrap(),
        ["input", "kspace"]
    );
    assert!(paired_keys(&["kspace", "input"]).is_err() && paired_keys(&[]).is_err());
}

#[test]
fn held_set_agrees_with_data_elem_and_plane_dtype() {
    let all = [
        DType::Bool,
        DType::I8,
        DType::U8,
        DType::I16,
        DType::U16,
        DType::I32,
        DType::U32,
        DType::I64,
        DType::U64,
        DType::F16,
        DType::BF16,
        DType::F32,
        DType::F64,
        DType::C64,
        DType::C128,
    ];
    for d in all {
        let numpy = HELD.contains(&d) && d != DType::BF16;
        let bound = plane_dtype!(d, T => Some(<T as PlaneElem>::DTYPE), else None);
        assert_eq!(bound, numpy.then_some(d), "{d:?}");
        assert_eq!(supported(d), HELD.contains(&d), "{d:?}");
    }
    for d in HELD {
        assert_eq!(Array::zeros_of(d, &[2]).unwrap().dtype(), d, "{d:?}");
        if d != DType::BF16 {
            let a = plane_dtype!(d, T => Array::zeros::<T>(&[2]).unwrap(), else unreachable!());
            assert_eq!(a.dtype(), d);
        }
    }
    assert!(Array::zeros_of(DType::Bool, &[2]).is_err());
}

#[test]
fn the_integer_phase_encode_axis_is_minus_two_for_w_minus_one_for_h_and_nothing_else() {
    assert_eq!(PeAxis::from_int(-2).unwrap(), PeAxis::W);
    assert_eq!(PeAxis::from_int(-1).unwrap(), PeAxis::H);
    for bad in [0, 1, -3, i64::MIN] {
        let e = PeAxis::from_int(bad).unwrap_err().to_string();
        assert!(e.contains(&format!("must be -1 or -2, got {bad}")), "{e}");
    }
    assert_eq!(PeAxis::from_declared(Some(-1), "x").unwrap(), PeAxis::H);
    let e = PeAxis::from_declared(None, "M4Raw")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("M4Raw needs phase_encode_axis (-1 or -2), got None"),
        "{e}"
    );
    let e = PeAxis::from_declared(Some(3), "M4Raw")
        .unwrap_err()
        .to_string();
    assert!(
        e.contains("M4Raw phase_encode_axis must be -1 or -2, got 3"),
        "{e}"
    );
}
