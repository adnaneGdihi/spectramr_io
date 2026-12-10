//! `DoubleAngleB1`, each rule with a planted violation: the map from channels 0 and `stride`
//! against the closed form in float64, the layout field consumed with or without a flip angle,
//! and the refusals: a non-positive or non-finite angle, a missing or malformed layout, fewer
//! than two flips (the owner's text), a layout past the channels and a complex recon.

use super::super::super::super::core::error::Error;
use super::super::super::super::sample::Meta;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::array::Array;
use super::super::super::super::sample::subject::{Entry, Subject};
use super::super::super::super::sample::{Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::DoubleAngleB1;
use num_complex::Complex;

const LAYOUT: &str = "flip_layout";

fn build(flip: Option<Meta>) -> Result<DoubleAngleB1, String> {
    let mut given = vec![
        ("key".to_owned(), Meta::Str("input".into())),
        ("output".to_owned(), Meta::Str("b1_map".into())),
        ("layout".to_owned(), Meta::Str(LAYOUT.into())),
    ];
    if let Some(f) = flip {
        given.push(("flip_deg".to_owned(), f));
    }
    let a = Args::new(&DoubleAngleB1::SPEC, &given).map_err(|e| e.to_string())?;
    let s = DoubleAngleB1::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

/// A recon of `c` channels over a 3 x 4 plane, value `f(channel, pixel)`.
fn subject(c: usize, layout: Option<Meta>, f: impl Fn(usize, usize) -> f32) -> Subject<'static> {
    let v: Vec<f32> = (0..c * 12).map(|i| f(i / 12, i % 12)).collect();
    let a = Array::owned(&[c, 3, 4, 1], v).unwrap();
    let img = Image::held(a, [[0.0; 4]; 4], Kind::Scalar, Domain::Image).unwrap();
    let mut s = Subject::new(vec![("input".into(), Entry::Image(img))]).unwrap();
    if let Some(m) = layout {
        s.insert(LAYOUT.into(), Entry::Meta(m));
    }
    s
}

fn ints(v: &[i64]) -> Meta {
    Meta::List(v.iter().map(|i| Meta::Int(*i)).collect())
}

fn run(st: &DoubleAngleB1, s: &mut Subject<'static>) -> Result<(), Error> {
    st.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
}

fn mag(c: usize, p: usize) -> f32 {
    1.0 + (c * 12 + p) as f32 * 0.25
}

#[test]
fn the_map_reads_channel_zero_and_the_stamped_stride() {
    let st = build(Some(Meta::Float(60.0))).unwrap();
    let mut s = subject(6, Some(ints(&[2, 3])), mag);
    run(&st, &mut s).unwrap();
    assert!(!s.contains(LAYOUT), "the layout field must be consumed");
    let b1 = s.image("b1_map").unwrap().data();
    assert_eq!(b1.shape(), [1, 3, 4, 1]);
    let got = b1.view::<f32>().unwrap();
    let alpha = 60f64.to_radians();
    for (p, &g) in got.iter().enumerate() {
        let q = (f64::from(mag(3, p)) / (2.0 * f64::from(mag(0, p)) + 1e-8)).clamp(-1.0, 1.0);
        let want = q.acos() / alpha;
        assert!((f64::from(g) - want).abs() <= 1e-5, "pixel {p}");
    }
}

#[test]
fn no_flip_angle_adds_nothing_and_refuses_a_stamped_layout() {
    for flip in [None, Some(Meta::None)] {
        let st = build(flip).unwrap();
        let mut s = subject(2, None, mag);
        run(&st, &mut s).unwrap();
        assert!(!s.contains("b1_map"));
        let e = run(&st, &mut subject(2, Some(ints(&[2, 1])), mag))
            .err()
            .unwrap();
        assert!(e.to_string().contains("no flip_deg was given"), "{e}");
    }
}

#[test]
fn a_non_positive_or_non_finite_angle_is_refused_at_build() {
    for bad in [0.0, -30.0, f64::NAN, f64::INFINITY] {
        let e = build(Some(Meta::Float(bad))).err().unwrap();
        assert!(e.contains("DoubleAngleB1 option flip_deg"), "{bad}: {e}");
    }
    assert!(build(Some(Meta::Str("60".into()))).is_err());
}

#[test]
fn a_missing_or_malformed_layout_is_refused() {
    let st = build(Some(Meta::Float(45.0))).unwrap();
    for layout in [
        None,
        Some(ints(&[2])),
        Some(ints(&[2, -1])),
        Some(Meta::Int(2)),
    ] {
        let e = run(&st, &mut subject(4, layout.clone(), mag))
            .err()
            .unwrap();
        assert!(
            e.to_string().contains("[flip count, stride]"),
            "{layout:?}: {e}"
        );
    }
}

#[test]
fn fewer_than_two_flips_raise_the_owners_text() {
    let st = build(Some(Meta::Float(45.0))).unwrap();
    let e = run(&st, &mut subject(4, Some(ints(&[1, 1])), mag))
        .err()
        .unwrap();
    assert_eq!(
        e.to_string(),
        "bart.b1_from_dam requires >= 2 flip measurements; got 1 along the 'flip' axis."
    );
}

#[test]
fn a_layout_past_the_channels_or_a_complex_recon_is_refused() {
    let st = build(Some(Meta::Float(45.0))).unwrap();
    // (channels, count, stride): channel `stride` exists in the last two, but not `count` flips.
    for (c, count, stride) in [(2, 2, 0), (2, 2, 2), (2, 2, 5), (3, 2, 2), (2, 3, 1)] {
        let e = run(&st, &mut subject(c, Some(ints(&[count, stride])), mag))
            .err()
            .unwrap();
        assert!(
            e.to_string().contains("flip channels at stride"),
            "{c} {count} {stride}: {e}"
        );
    }
    let fits = run(&st, &mut subject(4, Some(ints(&[2, 2])), mag));
    assert!(fits.is_ok(), "{fits:?}");
    let z = Array::owned(&[2, 3, 4, 1], vec![Complex::new(1f32, 0.0); 24]).unwrap();
    let img = Image::held(z, [[0.0; 4]; 4], Kind::Scalar, Domain::KSpace).unwrap();
    let mut s = Subject::new(vec![("input".into(), Entry::Image(img))]).unwrap();
    s.insert(LAYOUT.into(), Entry::Meta(ints(&[2, 1])));
    let e = run(&st, &mut s).err().unwrap();
    assert!(matches!(e, Error::Unsupported(_)), "{e}");
}
