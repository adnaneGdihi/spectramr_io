//! The tiled Gram leaf against the pair-by-pair reference: bitwise, NaN and infinities included.

use super::gram::leaf_pairwise;
use super::gram_tile::{SUB, leaf};
use super::{C64, Planes};
use crate::kernels::math::Real;
use num_complex::Complex;

fn values(n: usize, seed: u64, specials: bool) -> Vec<f64> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (0..n)
        .map(|k| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((s >> 11) as f64) / ((1u64 << 53) as f64) * 2.0 - 1.0;
            match (specials, k % 97) {
                (true, 13) => f64::NAN,
                (true, 41) => f64::INFINITY,
                (true, 77) => f64::NEG_INFINITY,
                (_, 5) => -0.0,
                _ => u * 1e3f64.powf(u),
            }
        })
        .collect()
}

fn same(a: &[C64], b: &[C64]) -> bool {
    let eq = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
    a.iter()
        .zip(b)
        .all(|(x, y)| eq(x.re, y.re) && eq(x.im, y.im))
}

fn check<T: Real>(x: Planes<'_, T>, pre: usize, c: usize, post: usize) {
    let spans = [0..post, 3..post, 1..post.min(SUB + 3), 0..post.min(2), 7..7];
    for p in 0..pre {
        for span in spans.iter().filter(|s| s.start <= s.end && s.end <= post) {
            let pairs = c * (c + 1) / 2;
            let (mut want, mut got) = (vec![C64::default(); pairs], vec![C64::default(); pairs]);
            leaf_pairwise(x, p, c, post, span.clone(), None, &mut want);
            leaf(x, p, c, post, span.clone(), &mut got);
            assert!(same(&want, &got), "c={c} post={post} span={span:?}");
        }
    }
}

#[test]
fn tiled_leaf_is_the_pairwise_leaf_bitwise() {
    for &(pre, c, post) in &[
        (1, 1, 9),
        (2, 3, 301),
        (1, 5, 130),
        (1, 16, 2048),
        (1, 8, 515),
    ] {
        for specials in [false, true] {
            let v = values(2 * pre * c * post, (c * post) as u64, specials);
            let z64: Vec<Complex<f64>> = v.chunks(2).map(|p| Complex::new(p[0], p[1])).collect();
            let z32: Vec<Complex<f32>> = z64
                .iter()
                .map(|z| Complex::new(z.re as f32, z.im as f32))
                .collect();
            let r32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            check(Planes::Complex(&z64), pre, c, post);
            check(Planes::Complex(&z32), pre, c, post);
            check(Planes::Pairs(&r32), pre, c, post);
            check(Planes::Pairs(&v), pre, c, post);
        }
    }
}
