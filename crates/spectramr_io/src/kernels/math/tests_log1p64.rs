//! `log1p64` bitwise against values computed in 300-bit arithmetic outside the crate
//! (`tests_log1p64_cases`), on the dispatched path and on both fma paths forced.

use super::log1p64::{log1p, log1p_soft};
use super::log1p64_dd::round_even;
use super::log1p64_tables::h;
use super::tests_log1p64_cases::LOG1P64;

fn same(got: f64, want: f64) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

#[test]
fn hex_literals_parse_exactly() {
    assert_eq!(h("0x1p+0"), 1.0);
    assert_eq!(h("-0x1.8p-1"), -0.75);
    assert_eq!(h("0x0p+0").to_bits(), 0);
    assert_eq!(h("0x1.62e42fefa39efp-1"), std::f64::consts::LN_2);
    assert_eq!(h("0x1.fffffffffffffp+1023"), f64::MAX);
    assert_eq!(h("0x1p-1022"), f64::MIN_POSITIVE);
    assert_eq!(h("0x1.0216818p+0").to_bits(), 0x3ff0_2168_1800_0000);
}

#[test]
fn round_even_breaks_ties_to_even() {
    for y in [
        0.5,
        1.5,
        2.5,
        -0.5,
        -1.5,
        -2.5,
        3.49,
        -3.51,
        1e7 + 0.5,
        -(2f64.powi(40)) - 0.5,
    ] {
        assert_eq!(round_even(y), y.round_ties_even(), "{y}");
    }
}

#[test]
fn log1p_specials() {
    assert_eq!(log1p(0.0).to_bits(), 0);
    assert_eq!(log1p(-0.0).to_bits(), (-0.0f64).to_bits());
    assert_eq!(log1p(f64::INFINITY), f64::INFINITY);
    assert_eq!(log1p(-1.0), f64::NEG_INFINITY);
    for x in [
        f64::NAN,
        -f64::NAN,
        -1.0 - f64::EPSILON,
        -2.0,
        f64::MIN,
        f64::NEG_INFINITY,
    ] {
        assert!(log1p(x).is_nan(), "log1p({x:e})");
    }
}

#[test]
fn log1p_is_correctly_rounded_on_hard_cases() {
    for &(x, w) in LOG1P64 {
        let (x, w) = (f64::from_bits(x), f64::from_bits(w));
        let got = log1p(x);
        assert!(same(got, w), "log1p({x:e}) = {got:e}, want {w:e}");
    }
}

/// The hardware fma and `libm::fma` give the same bits: on the hard cases (against the expected
/// value) and on 1M inputs over the whole domain, dense near 0 and -1.
#[cfg(target_arch = "x86_64")]
#[test]
fn log1p_fma_and_soft_paths_agree() {
    use super::log1p64::log1p_fma;
    assert!(
        std::arch::is_x86_feature_detected!("fma"),
        "the target nodes all have fma"
    );
    // SAFETY: fma was asserted above
    let fma = |x| unsafe { log1p_fma(x) };
    for &(x, w) in LOG1P64 {
        let (x, w) = (f64::from_bits(x), f64::from_bits(w));
        assert!(same(log1p_soft(x), w), "soft log1p({x:e})");
        assert!(same(fma(x), w), "fma log1p({x:e})");
    }
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for i in 0..1_000_000 {
        let r = next();
        let x = match i % 4 {
            0 => f64::from_bits(r),
            1 => f64::from_bits(r & 0x3fef_ffff_ffff_ffff) - 1.0,
            2 => f64::from_bits(r & 0x3fbf_ffff_ffff_ffff) * if r >> 63 == 0 { 1.0 } else { -1.0 },
            _ => -1.0 + f64::from_bits(r & 0x3f8f_ffff_ffff_ffff),
        };
        let (a, b) = (fma(x), log1p_soft(x));
        assert!(same(a, b), "log1p({x:e}): fma {a:e}, soft {b:e}");
    }
}

/// The whole worst-case list (`log1p.wc`, 347761 inputs) on both paths, against 300-bit values;
/// the case file holds little-endian (input, want) bit pairs and is generated outside the crate.
#[cfg(target_arch = "x86_64")]
#[test]
#[ignore = "needs LOG1P64_WC_CASES=<file>: cargo test --release -- --ignored"]
fn log1p_is_correctly_rounded_on_the_worst_case_list() {
    use super::log1p64::log1p_fma;
    let path = std::env::var("LOG1P64_WC_CASES").expect("LOG1P64_WC_CASES");
    let raw = std::fs::read(path).expect("the case file");
    assert!(raw.len().is_multiple_of(16) && !raw.is_empty());
    let word = |k: usize| u64::from_le_bytes(raw[8 * k..8 * k + 8].try_into().unwrap());
    let mut bad = Vec::new();
    for k in 0..raw.len() / 16 {
        let (x, w) = (f64::from_bits(word(2 * k)), f64::from_bits(word(2 * k + 1)));
        // SAFETY: every target node has fma; the dispatch test asserts it
        let (a, b) = (unsafe { log1p_fma(x) }, log1p_soft(x));
        if !(same(a, w) && same(b, w)) {
            bad.push((x, a, b, w));
        }
    }
    assert!(
        bad.is_empty(),
        "{} wrong, first {:?}",
        bad.len(),
        &bad[..bad.len().min(5)]
    );
}
