//! The chain against the owner's tests: construction refusals, `with_thetas`, the emitted twin
//! block, and a compound that is bitwise the same `apply` calls made one link at a time.

use super::super::core::error::Error;
use super::super::kernels::math::elementwise::magnitude_threads;
use super::chain::{ChainLink, DegradationChain};
use super::chain_check::{Available, ChainError, Requirement};
use super::tests::run;
use super::*;

fn link(axis: &str, theta: f64) -> ChainLink {
    ChainLink {
        axis: axis.into(),
        theta,
    }
}

fn chain(links: &[(&str, f64)]) -> std::result::Result<DegradationChain, ChainError> {
    DegradationChain::new(
        links.iter().map(|(a, t)| link(a, *t)).collect(),
        Available::default(),
    )
}

fn refusal(links: &[(&str, f64)]) -> ChainError {
    chain(links).expect_err("a refusal")
}

fn zc(n: usize) -> Vec<C32> {
    (0..n)
        .map(|i| {
            C32::new(
                ((i * 37 % 23) as f32 - 7.0) * 0.25,
                ((i * 11 % 17) as f32 - 5.0) * 0.1,
            )
        })
        .collect()
}

#[test]
fn an_empty_chain_is_refused() {
    let e = DegradationChain::new(vec![], Available::default())
        .err()
        .unwrap();
    assert!(e.to_string().contains("at least one link"), "{e}");
}

#[test]
fn an_unknown_axis_is_unapplicable() {
    let e = refusal(&[("not_an_axis", 0.5)]);
    assert!(
        matches!(&e, ChainError::Unapplicable(m) if m.contains("not a known degradation")),
        "{e}"
    );
}

#[test]
fn a_native_only_axis_is_unapplicable_and_says_so() {
    let e = refusal(&[("motion", 0.5)]);
    assert!(
        matches!(&e, ChainError::Unapplicable(m) if m.contains("native")),
        "{e}"
    );
}

#[test]
fn theta_outside_the_unit_interval_is_a_value_error() {
    for bad in [-0.01, 1.01, f64::NAN] {
        let e = refusal(&[("complex_gaussian", bad)]);
        assert!(
            matches!(&e, ChainError::Other(Error::Value(m)) if m.contains("theta")),
            "{e}"
        );
    }
}

#[test]
fn a_dual_bank_axis_is_unreplayable() {
    for a in [
        "b0",
        "chemical_shift",
        "gibbs",
        "gradient_nonlinearity",
        "magic_angle",
    ] {
        let e = refusal(&[(a, 0.5)]);
        assert!(
            matches!(&e, ChainError::Unreplayable(m) if m.contains("would not reproduce")),
            "{a}: {e}"
        );
    }
    assert_eq!(dual_bank().len(), 5);
}

#[test]
fn a_refused_registry_axis_is_refused_at_construction() {
    let e = refusal(&[("spin_history", 0.5)]);
    assert!(
        matches!(&e, ChainError::Other(Error::Value(m)) if m.contains("no 2-D slice")),
        "{e}"
    );
}

#[test]
fn a_requirement_is_checked_at_construction_against_what_is_declared() {
    let e = refusal(&[("coil_dropout", 0.5)]);
    assert!(matches!(
        e,
        ChainError::Missing {
            requirement: Requirement::Multicoil,
            ..
        }
    ));
    let have = Available(vec![Requirement::Multicoil]);
    assert!(DegradationChain::new(vec![link("coil_dropout", 0.5)], have).is_ok());
    let e = refusal(&[("field_contrast", 0.5)]);
    assert!(matches!(
        e,
        ChainError::Missing {
            requirement: Requirement::Qmaps,
            ..
        }
    ));
}

#[test]
fn with_thetas_keeps_axes_and_order_and_rejects_a_length_mismatch() {
    let c = chain(&[("complex_gaussian", 0.4), ("t2star_blur", 0.25)]).unwrap();
    let u = c.with_thetas(&[0.9, 0.1]).unwrap();
    assert_eq!(u.axes(), ["complex_gaussian", "t2star_blur"]);
    assert_eq!(u.thetas(), [0.9, 0.1]);
    let e = c.with_thetas(&[0.1]).err().unwrap();
    assert!(e.to_string().contains("length"), "{e}");
    assert!(c.with_thetas(&[0.1, 1.5]).is_err());
}

#[test]
fn the_twin_block_pins_every_native_stage_first_then_the_links() {
    let cfg = chain(&[("complex_gaussian", 0.4), ("t2star_blur", 0.25)])
        .unwrap()
        .to_digital_twin_config();
    assert!(cfg.enabled);
    assert_eq!(
        cfg.progressive_degradations,
        ["complex_gaussian", "t2star_blur"]
    );
    let mut native = table::names(Source::Twin);
    native.sort_unstable();
    let (pins, tail) = cfg.degradation_ranges.split_at(native.len());
    assert!(
        pins.iter()
            .zip(&native)
            .all(|((a, r), n)| a == n && *r == (0.0, 0.0))
    );
    assert!(pins.iter().any(|(a, _)| a == "noise"));
    assert_eq!(
        tail,
        [
            ("complex_gaussian".to_owned(), (0.4, 0.4)),
            ("t2star_blur".to_owned(), (0.25, 0.25))
        ]
    );
}

#[test]
fn a_compound_is_bitwise_the_links_applied_one_at_a_time() {
    let shape = [1, 1, 12, 10];
    let x = zc(120);
    let spec = [
        ("complex_gaussian", 0.4),
        ("gradient_delay", 0.6),
        ("t2star_blur", 0.25),
    ];
    for k in 1..=3 {
        let c = chain(&spec[..k]).unwrap();
        let mut out = vec![0f32; 120];
        c.apply(shape, Data::Complex(&x), 1234, &[], 2, &mut out)
            .unwrap();
        let mut cur = x.clone();
        for (a, t) in &spec[..k] {
            let Data::Complex(y) = run(
                Source::Registry,
                a,
                shape,
                *t,
                Data::Complex(&cur),
                &[],
                &Draws::default(),
                2,
            )
            .unwrap() else {
                unreachable!()
            };
            cur = y.to_vec();
        }
        let mut want = vec![0f32; 120];
        magnitude_threads(&cur, &mut want, 2).unwrap();
        assert!(
            out.iter()
                .zip(&want)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "{k} links"
        );
        assert!(out.iter().all(|v| *v >= 0.0));
    }
}

#[test]
fn a_real_input_is_lifted_once_and_the_result_is_a_magnitude() {
    let shape = [1, 1, 8, 8];
    let x: Vec<f32> = (0..64).map(|i| ((i * 7 % 13) as f32) - 6.0).collect();
    let c = chain(&[("complex_gaussian", 0.3), ("t2star_blur", 0.5)]).unwrap();
    let (mut a, mut b) = (vec![0f32; 64], vec![0f32; 64]);
    c.apply(shape, Data::Real(&x), 9, &[], 1, &mut a).unwrap();
    let z: Vec<C32> = x.iter().map(|&v| C32::new(v, 0.0)).collect();
    c.apply(shape, Data::Complex(&z), 9, &[], 1, &mut b)
        .unwrap();
    assert_eq!(a, b);
    assert!(a.iter().all(|v| *v >= 0.0));
}

#[test]
fn theta_zero_is_the_identity_for_the_axes_that_declare_it() {
    let shape = [1, 1, 8, 8];
    let x: Vec<f32> = (0..64).map(|i| 0.5 + (i % 5) as f32).collect();
    let c = chain(&[
        ("t2star_blur", 0.0),
        ("resolution_snr", 0.0),
        ("cartesian_undersamp", 0.0),
    ])
    .unwrap();
    let mut out = vec![0f32; 64];
    c.apply(shape, Data::Real(&x), 3, &[], 1, &mut out).unwrap();
    assert!(
        out.iter().zip(&x).all(|(a, b)| (a - b).abs() < 1e-4),
        "{out:?}"
    );
}

#[test]
fn the_seed_decides_the_noise_and_a_fixed_seed_repeats() {
    let shape = [1, 1, 8, 8];
    let x = zc(64);
    let c = chain(&[("complex_gaussian", 0.4)]).unwrap();
    let go = |s| {
        let mut o = vec![0f32; 64];
        c.apply(shape, Data::Complex(&x), s, &[], 1, &mut o)
            .unwrap();
        o
    };
    assert_eq!(go(7), go(7));
    assert_ne!(go(7), go(8));
}
