//! `image_scale` against its definition (mask element by element, in-place `ifft2c`, RSS,
//! quantile): bitwise for every kept region, NaN and infinities included.

use super::super::fft::{Dir, fft2c};
use super::super::math::elementwise::magnitude_threads;
use super::super::math::reduce::rss_eps_threads;
use super::scale::{Keep, image_scale};
use super::stats::quantile_scale;
use num_complex::Complex32;

#[allow(clippy::too_many_arguments)]
fn reference(
    k: &[Complex32],
    c: usize,
    n: usize,
    h: usize,
    w: usize,
    keep: &Keep,
    q: f64,
    eps: f64,
) -> f32 {
    let mut buf: Vec<Complex32> = (k.iter().enumerate())
        .map(|(i, &z)| {
            if keep.holds(i / w % h, i % w) {
                z
            } else {
                Complex32::new(0.0, 0.0)
            }
        })
        .collect();
    fft2c(&mut buf, (h, w, 1), Dir::Inverse, 1).unwrap();
    let mut rss = vec![0f32; n * h * w];
    if c > 1 {
        rss_eps_threads(&buf, &[c, n * h * w], 0, eps as f32, &mut rss, 1).unwrap();
    } else {
        magnitude_threads(&buf, &mut rss, 1).unwrap();
    }
    quantile_scale(&rss, q, eps, 1).unwrap()
}

fn data(len: usize, specials: bool) -> Vec<Complex32> {
    let mut s = 0x9e3779b97f4a7c15u64;
    (0..len)
        .map(|i| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let u = (s >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
            match (specials, i % 211) {
                (true, 17) => Complex32::new(f32::NAN, 0.0),
                (true, 101) => Complex32::new(f32::INFINITY, u),
                _ => Complex32::new(u, 0.3 - u * u),
            }
        })
        .collect()
}

#[test]
fn image_scale_matches_its_definition_bitwise() {
    for &(c, n, h, w) in &[(4, 1, 20, 16), (1, 2, 15, 9), (3, 1, 32, 33)] {
        let keeps = [
            Keep::All,
            Keep::Rows(h / 2 - 2..h / 2 + 2),
            Keep::Cols(3..w - 2),
            Keep::Window(1..h - 1, w / 3..w / 2),
            Keep::Rows(h - 2..h + 5),
            Keep::Cols(w..w),
        ];
        for specials in [false, true] {
            let k = data(c * n * h * w, specials);
            for keep in &keeps {
                for t in [1, 3] {
                    let got = image_scale(&k, c, n, h, w, keep, 0.99, 1e-8, t).unwrap();
                    let want = reference(&k, c, n, h, w, keep, 0.99, 1e-8);
                    assert!(
                        got.to_bits() == want.to_bits() || (got.is_nan() && want.is_nan()),
                        "{c}x{n}x{h}x{w} {keep:?} t={t}: {got} vs {want}"
                    );
                }
            }
        }
    }
}
