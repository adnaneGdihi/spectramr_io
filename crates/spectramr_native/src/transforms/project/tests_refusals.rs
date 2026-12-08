//! Inputs that used to panic (a zero divisor, `chunks_exact(0)`, an index into an empty plane, a
//! patch wider than its plane) raise named errors instead.

use super::super::super::rng::Stream;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::{DrawKey, Select, Stage, StageCtx};
use super::acquired::AcquiredMeasurement;
use super::espirit_stage::EspiritSensitivity;
use super::kspace_norm::normalized;
use super::kspace_scale::{Domain, PatchDims, ScaleSpec};
use super::mask_gen::generate;
use super::motion_blur::MotionBlur;
use super::resolution::ResolutionDegradation;
use super::slice_profile::{Profile, SliceProfile};
use super::smart_geometric::SmartGeometric;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn subject(name: &str, data: Array<'static>) -> Subject<'static> {
    let img = Image::held(data, EYE, Kind::Scalar, ImageDomain::Image).unwrap();
    Subject::new(vec![(name.into(), Entry::Image(img))]).unwrap()
}

fn apply(stage: &dyn Stage, mut s: Subject<'static>) -> String {
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    let e = stage.apply(&mut s, &mut StageCtx::new(Ok(key), 0, 1));
    e.unwrap_err().to_string()
}

#[test]
fn espirit_refuses_an_empty_coil_or_plane_axis() {
    let stage = EspiritSensitivity {
        acs_size: 2,
        kernel_size: 2,
        eigen_threshold: 0.02,
        keys: vec!["kspace".into()],
        strict: true,
        cache: None,
    };
    let empty_real = Array::owned::<f32>(&[0, 4, 4, 1], vec![]).unwrap();
    let empty_plane = Array::owned::<Complex<f32>>(&[2, 0, 4, 1], vec![]).unwrap();
    for x in [empty_real, empty_plane] {
        let e = apply(&stage, subject("kspace", x));
        assert!(e.contains("needs a non-empty (C, H, W) k-space"), "{e}");
    }
}

#[test]
fn a_kspace_patch_wider_than_its_plane_is_refused() {
    let spec = ScaleSpec {
        percentile: 0.99,
        eps: 1e-8,
        log_scaling: true,
        center_fraction: Some(1.5),
        domain: Domain::Kspace,
        patch: PatchDims::Spatial,
    };
    let x = Array::owned::<f32>(&[2, 4, 4, 1], vec![1.0; 32]).unwrap();
    let e = spec.of(&x, 1).unwrap_err().to_string();
    assert!(
        e.contains("center_fraction=1.5 asks for a 6x6 centre patch"),
        "{e}"
    );
}

#[test]
fn log_scaling_an_empty_channel_axis_is_refused() {
    let x = Array::owned::<f32>(&[0, 4, 4, 1], vec![]).unwrap();
    let e = normalized::<f32>(&x, 1.0, true, 1e-8, 1)
        .unwrap_err()
        .to_string();
    assert!(e.contains("got 0 along dim 0"), "{e}");
}

#[test]
fn an_acquired_measurement_of_no_coils_reports_no_line() {
    let x = Array::owned::<f32>(&[0, 4, 4, 1], vec![]).unwrap();
    let e = apply(&AcquiredMeasurement { pe_last: true }, subject("kspace", x));
    assert!(e.contains("a slice acquired no phase-encode line"), "{e}");
}

#[test]
fn a_mask_of_an_empty_plane_is_refused() {
    let s = Stream::from_seed(1);
    for kind in ["variable_density", "radial", "equispaced"] {
        let e = generate(kind, 0, 4, 2.0, 0.1, &s).unwrap_err().to_string();
        assert!(e.contains("needs a non-empty plane, got 0x4"), "{e}");
    }
}

#[test]
fn smart_geometric_refuses_empty_planes_and_unserved_dtypes() {
    let empty = Array::owned::<f32>(&[1, 0, 0, 1], vec![]).unwrap();
    let e = apply(&SmartGeometric { target: [4, 4] }, subject("input", empty));
    assert!(e.contains("sizes should be greater than 0"), "{e}");
    let x = Array::owned::<f32>(&[1, 3, 3, 1], vec![1.0; 9]).unwrap();
    let e = apply(&SmartGeometric { target: [0, 4] }, subject("input", x));
    assert!(e.contains("output (H: 0, W: 4)"), "{e}");
    let x = Array::owned::<i16>(&[1, 3, 3, 1], vec![1; 9]).unwrap();
    let e = apply(&SmartGeometric { target: [5, 5] }, subject("input", x));
    assert!(e.contains("not torch.int16"), "{e}");
    let x = Array::owned::<f32>(&[0, 3, 3, 1], vec![]).unwrap();
    let mut s = subject("input", x);
    let key = DrawKey {
        root: "7".into(),
        pass: 0,
        sample: "s".into(),
    };
    SmartGeometric { target: [5, 2] }
        .apply(&mut s, &mut StageCtx::new(Ok(key), 0, 2))
        .unwrap();
    assert_eq!(s.image("input").unwrap().data().shape(), &[0, 5, 2, 1]);
}

#[test]
fn slice_profile_refuses_an_empty_axis_and_a_bad_axis() {
    let stage = |z_axis| SliceProfile {
        profile: Profile::Gauss,
        thickness_mm: 4.0,
        thickness_text: "4.0".into(),
        kernel_length: 5,
        decimate: true,
        z_axis,
        keys: vec!["input".into()],
    };
    let x = || Array::owned::<f32>(&[1, 3, 3, 0], vec![]).unwrap();
    assert!(apply(&stage(3), subject("input", x())).contains("cannot reshape tensor of 0"));
    assert!(apply(&stage(4), subject("input", x())).contains("tuple index out of range"));
    assert!(apply(&stage(-1), subject("input", x())).contains("axis -1 out of bounds"));
}

#[test]
fn motion_blur_and_resolution_refuse_empty_axes_by_name() {
    let blur = |k| MotionBlur {
        intensity: 0.5,
        kernel_size: k,
        select: Select::default(),
        instance: "0".into(),
        given: Some([1.0, 0.0, 0.0]),
    };
    let empty = || Array::owned(&[1, 0, 5, 5], Vec::<f32>::new()).unwrap();
    assert!(apply(&blur(3), subject("input", empty())).contains("at least blur_kernel_size=3"));
    assert!(apply(&blur(0), subject("input", empty())).contains("needs blur_kernel_size >= 1"));
    assert!(apply(&blur(-3), subject("input", empty())).contains("number of steps"));
    let res = ResolutionDegradation {
        fractions: vec![0.5],
        thicknesses: vec![],
        keys: vec!["input".into()],
        profiles: vec![],
        run_seed: None,
        given: Some((0, None)),
    };
    let mut s = subject("input", empty());
    s.insert(
        "file_id".into(),
        Entry::Meta(super::super::super::sample::subject::Meta::Str("f".into())),
    );
    assert!(apply(&res, s).contains("cannot keep a (1, 2) block of a (0, 5) k-space."));
}

#[test]
fn synthetic_marker_refuses_a_draw_outside_a_draw_scope() {
    use super::marker::SyntheticMarker;
    let stage = SyntheticMarker {
        num_markers: 2,
        sigma_px: 2.0,
        amplitude: 1.0,
        seed: None,
        run_seed: None,
        given: None,
    };
    let x = Array::owned(&[1, 8, 8, 1], vec![0f32; 64]).unwrap();
    let mut s = subject("input", x);
    let id = Entry::Meta(super::super::super::sample::subject::Meta::Str(
        "scan".into(),
    ));
    s.insert("file_id".into(), id);
    let mut ctx = StageCtx::new(Err(super::super::stage::Missing::Scope), 0, 1);
    let e = stage.apply(&mut s, &mut ctx).unwrap_err().to_string();
    assert!(
        e.contains("synthetic_marker draws random parameters"),
        "{e}"
    );
}

#[test]
fn resolution_refuses_a_draw_outside_a_draw_scope() {
    use super::resolution::ResolutionDegradation;
    let stage = ResolutionDegradation {
        fractions: vec![0.6],
        thicknesses: vec![],
        keys: vec!["input".into()],
        profiles: vec![],
        run_seed: None,
        given: None,
    };
    let x = Array::owned(&[1, 8, 8, 1], vec![0f32; 64]).unwrap();
    let mut s = subject("input", x);
    let id = Entry::Meta(super::super::super::sample::subject::Meta::Str(
        "scan".into(),
    ));
    s.insert("file_id".into(), id);
    let mut ctx = StageCtx::new(Err(super::super::stage::Missing::Scope), 0, 1);
    let e = stage.apply(&mut s, &mut ctx).unwrap_err().to_string();
    assert!(
        e.contains("resolution_degradation draws random parameters"),
        "{e}"
    );
}

#[test]
fn the_acs_domain_refuses_a_phase_encode_axis_other_than_minus_one_or_two() {
    for bad in [0, 1, -3, 2] {
        let e = Domain::parse("acs", Some(bad)).err().unwrap().to_string();
        assert!(e.contains(&format!("must be -1 or -2, got {bad}")), "{e}");
    }
    let rows = |pe| Domain::parse("acs", pe).ok().unwrap() == Domain::Acs { rows: true };
    assert!(rows(Some(-2)));
    assert!(!rows(Some(-1)));
    assert!(Domain::parse("kspace", Some(0)).is_ok());
    assert!(Domain::parse("kspace", None).is_ok());
    assert!(Domain::parse("acs_window", None).is_ok());
    let e = Domain::parse("acs", None).err().unwrap().to_string();
    assert!(
        e.contains("phase_encode_axis") && e.contains("got None"),
        "{e}"
    );
}
