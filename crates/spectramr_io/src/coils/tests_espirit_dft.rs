//! `espirit_dft::RowDft`: the hand-written loop is the per-pixel accumulation it replaced, and
//! MKL's `zgemm` agrees with it to rounding, with NaN and +-Inf landing on the same entries.

use super::espirit_dft::RowDft;
use crate::kernels::linalg::C64;

fn data(n: usize, seed: u64) -> Vec<C64> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut r = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    (0..n).map(|_| C64::new(r(), r())).collect()
}

/// The loop `espirit_with` ran per pixel before the row product existed.
fn per_pixel(wx: &[C64], t: &[C64], span: usize, cc: usize) -> Vec<C64> {
    let mut out = Vec::new();
    for wrow in wx.chunks_exact(span) {
        let mut m = vec![C64::default(); cc];
        for (dx, &f) in wrow.iter().enumerate() {
            for (z, &tv) in m.iter_mut().zip(&t[dx * cc..][..cc]) {
                *z += f * tv;
            }
        }
        out.extend(m);
    }
    out
}

fn bits(v: &[C64]) -> Vec<u64> {
    v.iter()
        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
        .collect()
}

#[test]
fn native_is_the_per_pixel_loop_bitwise() {
    for (n, span, cc) in [(32, 11, 256), (7, 3, 9), (1, 1, 1)] {
        let (wx, t) = (data(n * span, 1), data(span * cc, 2));
        let mut got = vec![C64::default(); n * cc];
        RowDft::new(false)
            .unwrap()
            .apply(&wx, &t, span, cc, &mut got)
            .unwrap();
        assert_eq!(bits(&got), bits(&per_pixel(&wx, &t, span, cc)));
    }
}

#[test]
fn mismatched_sizes_raise() {
    let mut out = vec![C64::default(); 4];
    assert!(
        RowDft::new(false)
            .unwrap()
            .apply(&data(6, 1), &data(5, 2), 3, 2, &mut out)
            .is_err()
    );
}

#[cfg(feature = "mkl")]
#[test]
fn mkl_matches_native_with_non_finite_entries() {
    for (n, span, cc) in [(32, 11, 256), (17, 11, 64), (5, 3, 16)] {
        let (wx, mut t) = (data(n * span, 3), data(span * cc, 4));
        for (i, v) in [
            (1, f64::NAN),
            (cc + 2, f64::INFINITY),
            (2 * cc + 5, f64::NEG_INFINITY),
        ] {
            if i < t.len() {
                t[i].re = v;
            }
        }
        let (mut a, mut b) = (vec![C64::default(); n * cc], vec![C64::default(); n * cc]);
        RowDft::new(false)
            .unwrap()
            .apply(&wx, &t, span, cc, &mut a)
            .unwrap();
        RowDft::new(true)
            .unwrap()
            .apply(&wx, &t, span, cc, &mut b)
            .unwrap();
        let scale = a
            .iter()
            .filter(|z| z.re.is_finite() && z.im.is_finite())
            .fold(0f64, |m, z| m.max(z.norm()));
        for (x, y) in a.iter().zip(&b) {
            for (p, q) in [(x.re, y.re), (x.im, y.im)] {
                assert_eq!(
                    (
                        p.is_nan(),
                        p.is_infinite() && p > 0.0,
                        p.is_infinite() && p < 0.0
                    ),
                    (
                        q.is_nan(),
                        q.is_infinite() && q > 0.0,
                        q.is_infinite() && q < 0.0
                    ),
                    "{p} vs {q}"
                );
                if p.is_finite() {
                    assert!((p - q).abs() <= 1e-14 * scale, "{p} vs {q}");
                }
            }
        }
    }
}
