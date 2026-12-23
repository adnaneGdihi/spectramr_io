//! `exact` bitwise against values computed outside the crate (`tests_exact_cases`): ties and
//! near-midpoints, subnormals, inf and nan, overflow, a large ratio, both zero; every sign and order.

use num_complex::Complex;

use super::exact::{cabs, hypot, hypotf, log1pf};
use super::tests_exact_cases::{HYPOT32, HYPOT64, LOG1PF, LOG1PF_NEAR};

fn same64(got: f64, want: f64) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

fn same32(got: f32, want: f32) -> bool {
    got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan())
}

#[test]
fn hypot_is_correctly_rounded_on_hard_cases() {
    for &(a, b, w) in HYPOT64 {
        let (a, b, w) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(w));
        for (x, y) in [(a, b), (b, a), (-a, b), (a, -b), (-b, -a)] {
            let got = hypot(x, y);
            assert!(same64(got, w), "hypot({x:e}, {y:e}) = {got:e}, want {w:e}");
        }
    }
}

/// The fma and Dekker products give the same bits: on the hard cases (against the expected
/// value) and on 1M pairs over the whole exponent range, near and far in exponent.
#[cfg(target_arch = "x86_64")]
#[test]
fn hypot_fma_and_dekker_paths_agree() {
    use super::exact::{hypot_dekker, hypot_fma};
    assert!(
        std::arch::is_x86_feature_detected!("fma"),
        "the target nodes all have fma"
    );
    // SAFETY: fma was asserted above
    let fma = |x, y| unsafe { hypot_fma(x, y) };
    for &(a, b, w) in HYPOT64 {
        let (a, b, w) = (f64::from_bits(a), f64::from_bits(b), f64::from_bits(w));
        for (x, y) in [(a, b), (b, a), (-a, b), (a, -b), (-b, -a)] {
            assert!(same64(hypot_dekker(x, y), w), "dekker hypot({x:e}, {y:e})");
            assert!(same64(fma(x, y), w), "fma hypot({x:e}, {y:e})");
        }
    }
    let mut s = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    const MANT: u64 = (1 << 52) - 1;
    for i in 0..1_000_000 {
        let a = f64::from_bits(next() & 0x7FEF_FFFF_FFFF_FFFF);
        let b = match i % 3 {
            // the same exponent, or up to 60 binades below
            0 => f64::from_bits((a.to_bits() & !MANT) | (next() & MANT)),
            1 => f64::from_bits(a.to_bits().saturating_sub((next() % 60) << 52) ^ (next() & MANT)),
            _ => f64::from_bits(next() & 0x7FEF_FFFF_FFFF_FFFF),
        };
        let (d, f) = (hypot_dekker(a, b), fma(a, b));
        assert_eq!(
            d.to_bits(),
            f.to_bits(),
            "hypot({a:e}, {b:e}): dekker {d:e}, fma {f:e}"
        );
    }
}

/// `cabs_gt` answers as `cabs(z) > t` does, at the threshold itself and its neighbours, at the
/// range edges, and for inf and nan.
#[test]
fn cabs_gt_agrees_with_cabs_at_the_threshold() {
    use super::exact::cabs_gt;
    let mut s = 0x2545_F491_4F6C_DD1D_u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    let mut zs: Vec<Complex<f64>> = (0..200_000)
        .map(|_| {
            let e = (next() % 2000) as i32 - 1000;
            let u = |b: u64| (b >> 11) as f64 / (1u64 << 53) as f64 - 0.5;
            Complex::new(u(next()) * 2f64.powi(e), u(next()) * 2f64.powi(e))
        })
        .collect();
    zs.extend(
        [
            (0.0, 0.0),
            (f64::MIN_POSITIVE, 0.0),
            (5e-324, 5e-324),
            (f64::MAX, f64::MAX),
        ]
        .map(|(a, b)| Complex::new(a, b)),
    );
    zs.extend(
        [
            (f64::NAN, 1.0),
            (f64::NAN, f64::INFINITY),
            (f64::INFINITY, 0.0),
        ]
        .map(|(a, b)| Complex::new(a, b)),
    );
    for z in zs {
        let m = cabs(z);
        for t in [
            m,
            m.next_up(),
            m.next_down(),
            m * 0.5,
            m * 3.0,
            0.0,
            m * (1.0 + 1e-16),
            m * (1.0 - 1e-16),
        ] {
            assert_eq!(cabs_gt(z, t), cabs(z) > t, "z {z:e}, t {t:e}");
        }
    }
}

#[test]
fn hypotf_is_correctly_rounded_on_hard_cases() {
    for &(a, b, w) in HYPOT32 {
        let (a, b, w) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(w));
        for (x, y) in [(a, b), (b, a), (-a, b), (a, -b), (-b, -a)] {
            let got = hypotf(x, y);
            assert!(same32(got, w), "hypotf({x:e}, {y:e}) = {got:e}, want {w:e}");
        }
    }
}

#[test]
fn log1pf_is_correctly_rounded_on_hard_cases() {
    for &(x, w) in LOG1PF.iter().chain(LOG1PF_NEAR) {
        let (x, w) = (f32::from_bits(x), f32::from_bits(w));
        let got = log1pf(x);
        assert!(same32(got, w), "log1pf({x:e}) = {got:e}, want {w:e}");
    }
}

/// The row form gives the scalar's bits in every lane: the hard cases, the specials, and one float32
/// in 1021 over the whole range (all of them in the ignored test below).
#[test]
fn log1pf_row_is_the_scalar_bit_for_bit() {
    let hard = LOG1PF.iter().chain(LOG1PF_NEAR).map(|&(x, _)| x);
    let specials = [
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NAN,
        -1.0,
        -2.0,
        f32::MAX,
        1e-45,
    ];
    let xs: Vec<f32> = hard
        .chain(specials.map(f32::to_bits))
        .chain((0..=u32::MAX).step_by(1021))
        .map(f32::from_bits)
        .collect();
    row_is_scalar(&xs);
    for n in 0..9 {
        row_is_scalar(&xs[..n]);
    }
}

fn row_is_scalar(xs: &[f32]) {
    let mut got = vec![0f32; xs.len()];
    super::log1p::log1pf_row(xs, &mut got);
    for (&x, &g) in xs.iter().zip(&got) {
        assert!(same32(g, log1pf(x)), "row log1pf({x:e}) = {g:e}");
    }
}

#[test]
#[ignore = "4.3e9 inputs: cargo test --release -- --ignored"]
fn log1pf_row_is_the_scalar_for_every_float32() {
    std::thread::scope(|s| {
        for t in 0..8u64 {
            s.spawn(move || {
                for hi in (t << 13)..((t + 1) << 13) {
                    let xs: Vec<f32> = (0..1u32 << 16)
                        .map(|lo| f32::from_bits((hi as u32) << 16 | lo))
                        .collect();
                    row_is_scalar(&xs);
                }
            });
        }
    });
}

#[test]
fn the_cases_cover_subnormals_and_specials() {
    assert!(
        HYPOT64
            .iter()
            .any(|&(a, _, _)| f64::from_bits(a).is_subnormal())
    );
    assert!(
        HYPOT64
            .iter()
            .any(|&(a, b, _)| f64::from_bits(a).is_nan() || f64::from_bits(b).is_nan())
    );
    assert!(
        HYPOT32
            .iter()
            .any(|&(a, _, _)| f32::from_bits(a).is_subnormal())
    );
}

#[test]
fn cabs_is_hypot_in_both_precisions() {
    for &(a, b, _) in HYPOT64.iter().take(40) {
        let (a, b) = (f64::from_bits(a), f64::from_bits(b));
        assert!(same64(cabs(Complex::new(a, b)), hypot(a, b)));
        let (a32, b32) = (a as f32, b as f32);
        assert!(same32(cabs(Complex::new(a32, b32)), hypotf(a32, b32)));
    }
}

/// `libm::log1p` is within 1 ulp (2^-52 relative) of the exact value, so rounding it to float32 is
/// correct unless it lands within 4 float64 ulps of a float32 midpoint (`log1pf_near`). The
/// inputs that do are exactly `LOG1PF_NEAR`, whose expected values come from 300-bit arithmetic
/// outside the crate; `log1p::FIX` corrects the ones the plain rounding gets wrong.
#[test]
#[ignore = "4.3e9 inputs, about 2 minutes on 8 threads: cargo test --release -- --ignored"]
fn log1pf_rounding_is_safe_for_every_float32() {
    let bad: Vec<u32> = std::thread::scope(|s| {
        let parts: Vec<_> = (0..8u64)
            .map(|t| {
                s.spawn(move || {
                    let (lo, hi) = ((t << 29) as u32, (((t + 1) << 29) - 1) as u32);
                    (lo..=hi)
                        .filter(|&b| unsafe_rounding(f32::from_bits(b)))
                        .collect::<Vec<u32>>()
                })
            })
            .collect();
        parts.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    let near: Vec<u32> = LOG1PF_NEAR.iter().map(|&(x, _)| x).collect();
    let got = |b: u32| log1pf(f32::from_bits(b)).to_bits();
    let wrong: Vec<_> = LOG1PF_NEAR.iter().filter(|&&(x, w)| got(x) != w).collect();
    assert!(
        wrong.is_empty(),
        "log1pf off at near-midpoint inputs (input, want): {wrong:x?}"
    );
    let listed: Vec<_> = bad
        .iter()
        .map(|&b| (b, got(b)))
        .filter(|(b, _)| !near.contains(b))
        .collect();
    assert!(
        listed.is_empty(),
        "unlisted near-midpoint inputs (input, got): {listed:x?}"
    );
    assert_eq!(
        bad.len(),
        near.len(),
        "LOG1PF_NEAR lists inputs that are no longer near"
    );
}

fn unsafe_rounding(x: f32) -> bool {
    x.is_finite() && x > -1.0 && super::log1p::log1pf_near(libm::log1p(f64::from(x)))
}

/// The NaN and infinity bytes the device's `hypot_cr`/`hypot64_cr` copy (`tests/test_cuda_probes.py`
/// holds them to these): any infinity gives +inf, even beside a NaN; otherwise any NaN, whatever
/// its sign and payload, gives the positive quiet default, not the operand.
#[test]
fn hypot_nan_and_inf_bytes_are_the_defaults() {
    let n32 = [
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xff80_0001),
        f32::from_bits(0x7fa0_0000),
    ];
    for &n in &n32 {
        for x in [0.0f32, -3.5, n] {
            assert_eq!(hypotf(n, x).to_bits(), 0x7fc0_0000);
            assert_eq!(hypotf(x, n).to_bits(), 0x7fc0_0000);
        }
        assert_eq!(hypotf(n, f32::NEG_INFINITY).to_bits(), 0x7f80_0000);
        assert_eq!(hypotf(f32::INFINITY, n).to_bits(), 0x7f80_0000);
    }
    let n64 = [
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0xfff0_0000_0000_0001),
    ];
    for &n in &n64 {
        for x in [0.0f64, -3.5, n] {
            assert_eq!(hypot(n, x).to_bits(), 0x7ff8_0000_0000_0000);
            assert_eq!(hypot(x, n).to_bits(), 0x7ff8_0000_0000_0000);
        }
        assert_eq!(hypot(f64::NEG_INFINITY, n).to_bits(), 0x7ff0_0000_0000_0000);
    }
}
