//! The fdlibm Box–Muller against the platform libm one it replaced: within a few ulp on every
//! draw tried, the batched fill equal to the per-block transform at every start, and both draws
//! of a block finite on the extreme uniforms.

use super::super::stream::Stream;
use super::box_muller;

/// The draw the stream made with the platform libm before `normal64.rs`.
fn libm(a: u64, b: u64) -> [f64; 2] {
    let u1 = ((a >> 11) + 1) as f64 * (1.0 / (1u64 << 53) as f64);
    let u2 = (b >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
    let r = (-2.0 * u1.ln()).sqrt();
    let (s, c) = (std::f64::consts::TAU * u2).sin_cos();
    [r * c, r * s]
}

/// The distance in ulp at the larger magnitude, so a draw near zero is not penalised for an
/// absolute error far below its neighbours' spacing.
fn ulp(a: f64, b: f64) -> f64 {
    let scale = a.abs().max(b.abs()).max(f64::MIN_POSITIVE);
    (a - b).abs() / (scale * f64::EPSILON)
}

#[test]
fn draws_are_within_a_few_ulp_of_the_platform_libm() {
    let mut words = vec![0u64; 2 << 20];
    Stream::from_seed(41).fill_u64(0, &mut words).unwrap();
    let mut worst = 0f64;
    for p in words.as_chunks::<2>().0 {
        let (got, want) = (box_muller(p[0], p[1]), libm(p[0], p[1]));
        for k in 0..2 {
            worst = worst.max(ulp(got[k], want[k]));
        }
    }
    eprintln!(
        "normal64 vs libm: worst {worst:.2} ulp over {} blocks",
        words.len() / 2
    );
    assert!(worst <= 4.0, "{worst}");
}

#[test]
fn extreme_uniforms_give_finite_draws() {
    for (a, b) in [
        (0, 0),
        (u64::MAX, u64::MAX),
        (0, u64::MAX),
        (u64::MAX, 1 << 62),
    ] {
        let z = box_muller(a, b);
        assert!(z.iter().all(|v| v.is_finite()), "{a} {b} {z:?}");
        let w = libm(a, b);
        assert!(
            (z[0] - w[0]).abs() <= 1e-14 && (z[1] - w[1]).abs() <= 1e-14,
            "{z:?} {w:?}"
        );
    }
}

#[test]
fn a_fill_is_its_blocks_at_every_start_and_split() {
    let s = Stream::from_seed(9);
    let mut whole = vec![0f64; 1000];
    s.fill_normal_f64(0, &mut whole).unwrap();
    let mut words = vec![0u64; 1000];
    s.fill_u64(0, &mut words).unwrap();
    for start in [0usize, 1, 127, 128, 129, 511] {
        let mut part = vec![0f64; 1000 - start];
        s.fill_normal_f64(start as u64, &mut part).unwrap();
        assert_eq!(part, whole[start..], "start {start}");
    }
    let (lo, hi) = whole.split_at(333);
    let mut a = vec![0f64; lo.len()];
    let mut b = vec![0f64; hi.len()];
    s.fill_normal_f64(0, &mut a).unwrap();
    s.fill_normal_f64(333, &mut b).unwrap();
    assert!(a == lo && b == hi);
}
