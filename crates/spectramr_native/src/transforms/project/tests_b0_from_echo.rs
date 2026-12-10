//! `B0FromEcho` on synthetic coil images. Each rule has a planted violation that turns it red: a
//! known inter-echo phase is recovered in Hz; the coil sum runs over coil-major channels; echoes
//! past the second are unread; `delta_te: None` writes nothing; the plan's float is the output's;
//! a non-positive or non-finite `delta_te`, fewer than two echoes (the owner's text), a missing or
//! malformed layout, a layout that does not match the channels, real input and an unread option
//! are refused; the row is in the stage table.

use super::super::super::super::core::dtype::DType;
use super::super::super::super::sample::Array;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Domain, Image, Kind};
use super::super::super::stage::{Missing, Stage, StageCtx, StageSpec};
use super::super::super::stage_kinds::row;
use super::{B0FromEcho, DELTA_TE_TEXT, NAME};
use num_complex::Complex;

const DTE: f64 = 0.00246;
const HW: (usize, usize) = (3, 4);

fn s(v: &str) -> Meta {
    Meta::Str(v.into())
}

fn given(delta_te: Meta, mode: &str) -> Vec<(String, Meta)> {
    vec![
        ("image_key".into(), s("input")),
        ("out_key".into(), s("b0_map")),
        ("layout_key".into(), s("bart_layout")),
        ("delta_te".into(), delta_te),
        ("precision_mode".into(), s(mode)),
        ("compute".into(), Meta::None),
    ]
}

fn build(g: &[(String, Meta)]) -> Result<B0FromEcho, String> {
    let a = Args::new(&B0FromEcho::SPEC, g).map_err(|e| e.to_string())?;
    let st = B0FromEcho::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(st)
}

fn stage(mode: &str) -> B0FromEcho {
    build(&given(Meta::Float(DTE), mode)).unwrap()
}

/// Coil-major images where echo `e` of coil `c` at pixel `p` is `a_cp exp(i (theta_c + e phi_p))`.
fn images(coils: usize, echoes: usize, phi: &[f32]) -> Vec<Complex<f32>> {
    let hw = phi.len();
    let mut z = Vec::with_capacity(coils * echoes * hw);
    for c in 0..coils {
        for e in 0..echoes {
            for (p, &ph) in phi.iter().enumerate() {
                let amp = 1.0 + 0.3 * c as f32 + 0.1 * p as f32;
                let theta = 0.7 * c as f32 - 0.2;
                z.push(Complex::from_polar(amp, theta + e as f32 * ph));
            }
        }
    }
    z
}

fn phases() -> Vec<f32> {
    (0..HW.0 * HW.1).map(|p| -2.5 + 0.41 * p as f32).collect()
}

fn subject(z: Vec<Complex<f32>>, layout: Meta) -> Subject<'static> {
    let n = z.len() / (HW.0 * HW.1);
    let a = Array::owned(&[n, HW.0, HW.1, 1], z).unwrap();
    let img = Image::new(a, None, Kind::Scalar, Domain::Image).unwrap();
    Subject::new(vec![
        ("input".into(), Entry::Image(img)),
        ("bart_layout".into(), Entry::Meta(layout)),
    ])
    .unwrap()
}

fn lay(c: i64, e: i64) -> Meta {
    Meta::List(vec![Meta::Int(c), Meta::Int(e)])
}

fn run(st: &B0FromEcho, sub: &mut Subject<'static>) -> Result<(), String> {
    st.apply(sub, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
        .map_err(|e| e.to_string())
}

fn b0(sub: &Subject<'static>) -> Vec<f64> {
    let d = sub.image("b0_map").unwrap().data();
    assert_eq!(d.shape(), &[1, HW.0, HW.1, 1]);
    match d.dtype() {
        DType::F32 => d
            .view::<f32>()
            .unwrap()
            .iter()
            .map(|&v| f64::from(v))
            .collect(),
        DType::F64 => d.view::<f64>().unwrap().to_vec(),
        t => panic!("unexpected {}", t.name()),
    }
}

#[test]
fn a_known_inter_echo_phase_is_recovered_in_hz() {
    let phi = phases();
    let mut sub = subject(images(3, 4, &phi), lay(3, 4));
    run(&stage("single"), &mut sub).unwrap();
    let got = b0(&sub);
    for (g, &ph) in got.iter().zip(&phi) {
        let want = f64::from(ph) / (2.0 * std::f64::consts::PI * DTE);
        assert!(
            (g - want).abs() <= 1e-3 * want.abs().max(1.0),
            "{g} vs {want}"
        );
    }
    assert_eq!(
        sub.keys().collect::<Vec<_>>(),
        ["input", "bart_layout", "b0_map"]
    );
}

#[test]
fn the_coil_sum_reads_coil_major_channels_and_ignores_later_echoes() {
    let phi = phases();
    let z = images(2, 3, &phi);
    let mut want = subject(z.clone(), lay(2, 3));
    run(&stage("single"), &mut want).unwrap();
    // Planted: scrambling echo 2 changes nothing; reading the layout echo-major does.
    let mut later = z.clone();
    let hw = phi.len();
    for c in 0..2 {
        later[(c * 3 + 2) * hw..(c * 3 + 3) * hw].fill(Complex::new(9.0, -9.0));
    }
    let mut same = subject(later, lay(2, 3));
    run(&stage("single"), &mut same).unwrap();
    assert_eq!(b0(&same), b0(&want));
    let mut swapped = subject(z, lay(3, 2));
    run(&stage("single"), &mut swapped).unwrap();
    assert_ne!(b0(&swapped), b0(&want));
}

#[test]
fn without_delta_te_the_stage_writes_nothing() {
    let st = build(&given(Meta::None, "single")).unwrap();
    let mut sub = subject(images(2, 1, &phases()), lay(2, 1));
    run(&st, &mut sub).unwrap();
    assert!(!sub.contains("b0_map"));
}

#[test]
fn the_output_is_the_plans_float() {
    let phi = phases();
    let mut single = subject(images(2, 2, &phi), lay(2, 2));
    run(&stage("single"), &mut single).unwrap();
    let mut double = subject(images(2, 2, &phi), lay(2, 2));
    run(&stage("double"), &mut double).unwrap();
    assert_eq!(double.image("b0_map").unwrap().data().dtype(), DType::F64);
    assert_eq!(b0(&double), b0(&single));
    let mut half = subject(images(2, 2, &phi), lay(2, 2));
    run(&stage("half"), &mut half).unwrap();
    assert_eq!(half.image("b0_map").unwrap().data().dtype(), DType::F16);
}

#[test]
fn a_non_positive_or_non_finite_delta_te_is_refused_with_the_owners_text() {
    for bad in [
        Meta::Float(0.0),
        Meta::Float(-1e-3),
        Meta::Float(f64::NAN),
        Meta::Int(0),
    ] {
        let e = build(&given(bad, "single")).err().unwrap();
        assert_eq!(e, DELTA_TE_TEXT);
    }
    assert!(build(&given(s("2ms"), "single")).is_err());
}

#[test]
fn fewer_than_two_echoes_raise_the_owners_text() {
    let mut sub = subject(images(3, 1, &phases()), lay(3, 1));
    let e = run(&stage("single"), &mut sub).err().unwrap();
    assert_eq!(
        e,
        "bart.b0_from_echo requires >= 2 echoes; got 1 along the 'echo' axis."
    );
}

#[test]
fn a_missing_malformed_or_mismatched_layout_is_refused() {
    let z = images(2, 2, &phases());
    for bad in [
        Meta::None,
        lay(2, 0),
        lay(-2, 2),
        Meta::List(vec![Meta::Int(4)]),
        s("2x2"),
    ] {
        let mut sub = subject(z.clone(), bad);
        let e = run(&stage("single"), &mut sub).err().unwrap();
        assert!(e.contains("holds no [coil, echo] layout"), "{e}");
    }
    let mut sub = subject(z, lay(3, 2));
    let e = run(&stage("single"), &mut sub).err().unwrap();
    assert!(e.contains("the layout [3, 2] needs (6, H, W, 1)"), "{e}");
}

#[test]
fn real_input_is_refused() {
    let a = Array::owned(&[4, HW.0, HW.1, 1], vec![1.0f32; 4 * HW.0 * HW.1]).unwrap();
    let img = Image::new(a, None, Kind::Scalar, Domain::Image).unwrap();
    let mut sub = Subject::new(vec![
        ("input".into(), Entry::Image(img)),
        ("bart_layout".into(), Entry::Meta(lay(2, 2))),
    ])
    .unwrap();
    let e = run(&stage("single"), &mut sub).err().unwrap();
    assert!(e.contains("complex64 coil images, got float32"), "{e}");
}

#[test]
fn an_unknown_option_is_refused_and_the_row_is_in_the_table() {
    let mut g = given(Meta::Float(DTE), "single");
    g.push(("echo_axis".into(), Meta::Int(1)));
    assert!(build(&g).is_err());
    assert!(row(NAME).is_some());
}
