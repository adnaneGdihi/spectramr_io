//! `field_maps::poly2` against the per-pixel fold it replaced: finite and infinite values bitwise,
//! NaN by position only, since LLVM may commute an add and so pick either operand's NaN payload.

use super::super::kernels::math::axis::linspace_f32;
use super::field_maps::{Mono, poly2};

type Term = (f32, Mono, Option<f32>);

fn fold(terms: &[Term], h: usize, w: usize) -> Vec<f32> {
    let (ys, xs) = (linspace_f32(-1.0, 1.0, h), linspace_f32(-1.0, 1.0, w));
    let mut out = Vec::with_capacity(h * w);
    for &y in &ys {
        for &x in &xs {
            let mut acc: Option<f32> = None;
            for &(c, m, s) in terms {
                let mut t = match m {
                    Mono::One => c,
                    Mono::X => c * x,
                    Mono::Y => c * y,
                    Mono::X2 => c * (x * x),
                    Mono::Y2 => c * (y * y),
                    Mono::Xy => c * x * y,
                };
                if let Some(s) = s {
                    t *= s;
                }
                acc = Some(acc.map_or(t, |a| a + t));
            }
            out.push(acc.unwrap_or(0.0));
        }
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter()
        .map(|x| {
            if x.is_nan() {
                f32::NAN.to_bits()
            } else {
                x.to_bits()
            }
        })
        .collect()
}

#[test]
fn poly2_matches_the_per_pixel_fold_bitwise() {
    let nan = f32::from_bits(0x7fc0_1234);
    let sets: [&[Term]; 5] = [
        &[],
        &[
            (0.05, Mono::X2, None),
            (0.054, Mono::Y2, None),
            (-0.27, Mono::Xy, None),
            (-0.93, Mono::X, None),
            (-0.22, Mono::Y, None),
            (-0.87, Mono::One, None),
        ],
        &[
            (0.3, Mono::One, Some(0.05)),
            (-1.1, Mono::X, Some(0.1)),
            (0.7, Mono::Y, Some(0.1)),
            (0.2, Mono::X2, None),
            (-0.4, Mono::Y2, None),
            (1.3, Mono::Xy, Some(0.3)),
        ],
        &[
            (nan, Mono::X, None),
            (f32::INFINITY, Mono::Y2, Some(-0.0)),
            (-0.0, Mono::One, None),
        ],
        &[
            (f32::NEG_INFINITY, Mono::Xy, None),
            (1e-30, Mono::X2, Some(1e-10)),
        ],
    ];
    for terms in sets {
        for (h, w) in [(0, 4), (1, 1), (3, 5), (17, 33), (320, 320)] {
            assert_eq!(
                bits(&poly2(terms, h, w)),
                bits(&fold(terms, h, w)),
                "{h}x{w}"
            );
        }
    }
}
