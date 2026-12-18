//! Dataset links through the stages: keys reading one buffer come out of `kspace_norm` and
//! `rep_masking` reading one buffer, and every key's bytes equal those of the same subject with
//! each key in its own buffer (the path without links).

use super::super::super::masks::rep::Mode;
use super::super::super::masks::rep_draw::Pattern;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::sample::{Domain as ImageDomain, Image, Kind};
use super::super::stage::Stage;
use super::super::testkit::ctx;
use super::kspace_norm::KSpaceNormalization;
use super::kspace_scale::{Domain, PatchDims, ScaleSpec};
use super::rep_masking::ComplementaryRepMasking;
use num_complex::Complex;

const EYE: [[f64; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];
const SHAPE: [usize; 4] = [2, 6, 16, 2];

fn data(seed: u32) -> Array<'static> {
    let n: usize = SHAPE.iter().product();
    let z: Vec<Complex<f32>> = (0..n)
        .map(|i| {
            let v = ((i as u32).wrapping_mul(2654435761) ^ seed) % 1000;
            Complex::new(v as f32 / 37.0 - 9.0, (v % 17) as f32 - 4.5)
        })
        .collect();
    Array::owned(&SHAPE, z).unwrap()
}

fn image(a: Array<'static>) -> Entry<'static> {
    Entry::Image(Image::held(a, EYE, Kind::Scalar, ImageDomain::Image).unwrap())
}

/// `input`, `measured_kspace` and `kspace_source` over one buffer, `target` and `kspace` over
/// another (`linked`), or each in its own copy of the same values.
fn subject(linked: bool) -> Subject<'static> {
    let (i, t) = (data(1), data(2));
    let (i, t) = if linked {
        (i.into_shared(), t.into_shared())
    } else {
        (i, t)
    };
    let mut entries = vec![("file_id".to_string(), Entry::Meta(Meta::Str("f7".into())))];
    for (k, a) in [
        ("input", &i),
        ("measured_kspace", &i),
        ("kspace_source", &i),
        ("target", &t),
        ("kspace", &t),
    ] {
        let a = if linked {
            a.clone()
        } else {
            a.clone().into_owned()
        };
        entries.push((k.to_string(), image(a)));
    }
    Subject::new(entries).unwrap()
}

fn norm() -> KSpaceNormalization {
    KSpaceNormalization {
        scale: ScaleSpec {
            percentile: 0.99,
            eps: 1e-8,
            log_scaling: true,
            center_fraction: None,
            domain: Domain::Kspace,
            patch: PatchDims::Spatial,
        },
        input_reference: false,
    }
}

fn rep() -> ComplementaryRepMasking {
    ComplementaryRepMasking {
        acceleration: 4.0,
        center_fraction: 0.08,
        mode: Mode::Independent,
        seed: 3,
        pattern: Pattern::Lines,
        pattern_name: "cartesian_1d".into(),
    }
}

fn run(stages: &[&dyn Stage], linked: bool) -> Subject<'static> {
    let mut s = subject(linked);
    for st in stages {
        st.apply(&mut s, &mut ctx(true, 2)).unwrap();
    }
    s
}

fn ptr(s: &Subject<'_>, k: &str) -> *const u8 {
    s.image(k).unwrap().data().bytes().as_ptr()
}

fn assert_bitwise(a: &Subject<'_>, b: &Subject<'_>) {
    let keys: Vec<&str> = a.keys().collect();
    assert_eq!(keys, b.keys().collect::<Vec<_>>());
    for k in keys {
        match (a.get(k).unwrap(), b.get(k).unwrap()) {
            (Entry::Image(x), Entry::Image(y)) => {
                assert_eq!(x.data().shape(), y.data().shape(), "{k}");
                assert_eq!(x.data().bytes(), y.data().bytes(), "{k}");
            }
            (Entry::Array { data: x, .. }, Entry::Array { data: y, .. }) => {
                assert_eq!(x.bytes(), y.bytes(), "{k}")
            }
            (x, y) => assert_eq!(format!("{x:?}"), format!("{y:?}"), "{k}"),
        }
    }
}

#[test]
fn kspace_norm_normalises_a_linked_group_once_and_its_keys_share_the_result() {
    let (got, want) = (run(&[&norm()], true), run(&[&norm()], false));
    assert_bitwise(&got, &want);
    assert_eq!(ptr(&got, "input"), ptr(&got, "measured_kspace"));
    assert_eq!(ptr(&got, "target"), ptr(&got, "kspace"));
    assert_ne!(ptr(&got, "input"), ptr(&got, "target"));
    // `kspace_source` takes its own scale, so it never joins the input's group.
    assert_ne!(ptr(&got, "kspace_source"), ptr(&got, "input"));
    assert_ne!(ptr(&want, "input"), ptr(&want, "measured_kspace"));
}

#[test]
fn rep_masking_serves_the_masked_input_as_measured_kspace_and_the_link_survives_norm() {
    let r = rep();
    for linked in [false, true] {
        let got = run(&[&r], linked);
        assert_eq!(ptr(&got, "input"), ptr(&got, "measured_kspace"));
        assert!(got.image("input").unwrap().data().is_shared());
    }
    let (got, want) = (run(&[&r, &norm()], true), run(&[&r, &norm()], false));
    assert_bitwise(&got, &want);
    assert_eq!(ptr(&got, "input"), ptr(&got, "measured_kspace"));
    assert_eq!(ptr(&got, "target"), ptr(&got, "kspace"));
}

#[test]
fn a_shared_buffer_refuses_writes_and_a_stage_that_owns_its_output_copies_it() {
    let mut s = run(&[&rep()], true);
    let im = s.image_mut("measured_kspace").unwrap();
    assert!(im.data().clone().view_mut::<Complex<f32>>().is_err());
    let before = s.image("input").unwrap().data().bytes().to_vec();
    let mut owned = s
        .image_mut("measured_kspace")
        .unwrap()
        .take_data()
        .unwrap()
        .into_owned();
    owned.view_mut::<Complex<f32>>().unwrap()[0] = Complex::new(1e9, 0.0);
    assert_eq!(s.image("input").unwrap().data().bytes(), &before[..]);
}
