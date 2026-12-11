//! Closed-form checks of `bloch.rs` against the owner's equations, evaluated in f64.

use super::bloch::{Contrast, Seq, normalize, synthesize, synthesize_threads};

fn seq(tr: f32, te: f32, ti: f32, alpha: f32) -> Seq {
    Seq {
        tr_ms: tr,
        te_ms: te,
        ti_ms: ti,
        alpha,
        b_value: 0.0,
        adc: 0.8e-3,
    }
}

fn one(c: Contrast, p: &Seq) -> f32 {
    let mut out = [0f32];
    synthesize(c, &[0.8], &[1000.0], &[100.0], p, &mut out);
    out[0]
}

fn close(a: f32, b: f64) {
    assert!(
        ((a as f64) - b).abs() <= 1e-5 * b.abs().max(1e-3),
        "{a} vs {b}"
    );
}

#[test]
fn an_unknown_contrast_name_raises_by_name() {
    let e = Contrast::from_name("flair").unwrap_err().to_string();
    assert!(e.contains("\"flair\""), "{e}");
    assert_eq!(
        Contrast::from_name("gradient_echo").unwrap(),
        Contrast::GradientEcho
    );
    assert!(Contrast::from_code(7).is_err());
}

#[test]
fn absent_contrast_is_inferred_from_ti_then_te() {
    assert_eq!(Contrast::infer(150.0, 10.0), Contrast::InversionRecovery);
    assert_eq!(Contrast::infer(0.0, 60.0), Contrast::SpinEcho);
    assert_eq!(Contrast::infer(0.0, 10.0), Contrast::GradientEcho);
}

#[test]
fn spin_echo_matches_the_owner_equation() {
    let (tr, te) = (2000.0f64, 20.0f64);
    let want = 0.8 * (1.0 - (-tr / 1000.0 / 1.0).exp()) * (-te / 1000.0 / 0.1).exp();
    close(one(Contrast::SpinEcho, &seq(2000.0, 20.0, 0.0, 0.0)), want);
}

#[test]
fn inversion_recovery_is_the_absolute_value_form() {
    let (tr, te, ti) = (2000.0f64, 20.0f64, 500.0f64);
    let t1 = 1.0f64;
    let want = 0.8
        * (1.0 - 2.0 * (-ti / 1000.0 / t1).exp() + (-tr / 1000.0 / t1).exp()).abs()
        * (-te / 1000.0 / 0.1).exp();
    close(
        one(Contrast::InversionRecovery, &seq(2000.0, 20.0, 500.0, 0.0)),
        want,
    );
}

#[test]
fn diffusion_weighting_multiplies_the_spin_echo_by_the_adc_decay() {
    let mut p = seq(2000.0, 20.0, 0.0, 0.0);
    p.b_value = 1000.0;
    let se = one(Contrast::SpinEcho, &seq(2000.0, 20.0, 0.0, 0.0)) as f64;
    close(
        one(Contrast::DiffusionWeighted, &p),
        se * (-1000.0f64 * 0.8e-3).exp(),
    );
}

#[test]
fn gradient_echo_uses_the_small_denominator_branch_without_nan() {
    // alpha = 0 makes the denominator 1 - e1 (tiny for a short TR over a long T1): the owner's
    // approximation alpha * TR / T1 * E2 is then exactly zero.
    let mut out = [0f32];
    synthesize(
        Contrast::GradientEcho,
        &[0.8],
        &[1e6],
        &[100.0],
        &seq(1e-3, 2.0, 0.0, 0.0),
        &mut out,
    );
    assert_eq!(out[0], 0.0);
    // alpha = pi / 2: cos = 0, so the Ernst form is sin * (1 - e1) * e2.
    let a = std::f64::consts::FRAC_PI_2;
    let e1 = (-2000.0f64 / 1000.0 / 1.0).exp();
    let want = 0.8 * (a.sin() * (1.0 - e1)) * (-2.0f64 / 1000.0 / 0.1).exp();
    close(
        one(Contrast::GradientEcho, &seq(2000.0, 2.0, 0.0, a as f32)),
        want,
    );
}

#[test]
fn a_uniform_volume_is_clamped_not_stretched() {
    let mut s = [0.4f32, 0.4, 0.4];
    normalize(&mut s);
    assert_eq!(s, [0.4, 0.4, 0.4]);
}

#[test]
fn a_varied_volume_is_min_max_normalised_to_zero_one() {
    let mut s = [0.2f32, 0.6, 1.0];
    normalize(&mut s);
    assert!(
        (s[0] - 0.0).abs() < 1e-6 && (s[2] - 1.0).abs() < 1e-6,
        "{s:?}"
    );
}

#[test]
fn threaded_synthesis_is_bitwise_the_serial_one() {
    let n = 300_001;
    let rho: Vec<f32> = (0..n).map(|i| (i % 97) as f32 / 97.0).collect();
    let t1: Vec<f32> = (0..n).map(|i| 300.0 + (i % 1013) as f32).collect();
    let t2: Vec<f32> = (0..n).map(|i| 20.0 + (i % 211) as f32).collect();
    let p = seq(2000.0, 90.0, 0.0, 1.2);
    let mut one = vec![0f32; n];
    synthesize(Contrast::SpinEcho, &rho, &t1, &t2, &p, &mut one);
    for threads in [2, 3, 8] {
        let mut many = vec![0f32; n];
        synthesize_threads(Contrast::SpinEcho, &rho, &t1, &t2, &p, &mut many, threads).unwrap();
        let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&one), bits(&many), "threads={threads}");
    }
}
