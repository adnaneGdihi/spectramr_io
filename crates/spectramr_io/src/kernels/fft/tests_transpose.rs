//! `transpose`'s AVX blocks against the scalar index rule, bit for bit (NaN payloads included),
//! over odd sizes, rolls that wrap inside a block, and both scale cases.

use super::transpose::{gather, scatter};
use num_complex::Complex;

type C32 = Complex<f32>;

fn data(len: usize) -> Vec<C32> {
    (0..len)
        .map(|i| match i % 37 {
            5 => C32::new(f32::from_bits(0x7fa0_0001), -0.0), // signalling NaN payload
            9 => C32::new(f32::NEG_INFINITY, f32::from_bits(0xffc0_1234)),
            _ => C32::new(i as f32 * 0.5 - 7.0, -(i as f32) / 3.0),
        })
        .collect()
}

fn bits(v: &[C32]) -> Vec<(u32, u32)> {
    v.iter().map(|z| (z.re.to_bits(), z.im.to_bits())).collect()
}

#[test]
#[cfg(target_arch = "x86_64")]
fn blocks_match_the_scalar_rule() {
    // The blocks need only AVX; `available` further limits where the pass uses them.
    if !std::arch::is_x86_feature_detected!("avx") {
        return;
    }
    for (n, inner, w, roll) in [
        (12, 9, 9, 0),
        (13, 21, 8, 5),
        (320, 70, 51, 160),
        (7, 6, 6, 3),
        (16, 16, 13, 14),
    ] {
        for c0 in [0, inner - w] {
            let from = data(n * inner);
            let mut t = vec![C32::default(); w * n];
            gather(&from, &mut t, (n, inner, c0, w, roll));
            let mut want = vec![C32::default(); w * n];
            for r in 0..n {
                for k in 0..w {
                    want[k * n + (r + roll) % n] = from[r * inner + c0 + k];
                }
            }
            assert_eq!(
                bits(&t),
                bits(&want),
                "gather n {n} inner {inner} w {w} roll {roll}"
            );
            for scale in [None, Some(0.125f32), Some(-3.0)] {
                let mut to = data(n * inner);
                let mut want = to.clone();
                scatter(&t, &mut to, (n, inner, c0, w, roll), scale);
                for r in 0..n {
                    for k in 0..w {
                        let v = t[k * n + r];
                        want[((r + roll) % n) * inner + c0 + k] = scale.map_or(v, |c| v * c);
                    }
                }
                assert_eq!(
                    bits(&to),
                    bits(&want),
                    "scatter n {n} w {w} roll {roll} {scale:?}"
                );
            }
        }
    }
}
