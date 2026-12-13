use super::super::kernels::linalg::{Planes, PlanesMut};
use super::super::rng::Stream;
use super::combine::{sense_floor_threads, unit_coil_rss_threads};
use super::compress::{Solver, apply_bases_threads, band, fit_bases_threads};
use num_complex::Complex;

type C = Complex<f32>;

fn noise(n: usize, seed: u64) -> Vec<C> {
    let mut z = vec![0f32; 2 * n];
    Stream::from_seed(seed).fill_normal_f32(0, &mut z).unwrap();
    z.as_chunks::<2>()
        .0
        .iter()
        .map(|p| C::new(p[0], p[1]))
        .collect()
}

/// `(s, c, n)` data of rank `r` (coil profiles with energies 10^-j) plus `sigma` noise.
fn low_rank(s: usize, c: usize, n: usize, r: usize, sigma: f32) -> Vec<C> {
    let prof = noise(s * c * r, 1);
    let lat = noise(s * r * n, 2);
    let mut x = noise(s * c * n, 3);
    for z in x.iter_mut() {
        *z *= sigma;
    }
    for p in 0..s {
        for ch in 0..c {
            for j in 0..r {
                let a = prof[(p * c + ch) * r + j] * 10f32.powi(-(j as i32));
                for q in 0..n {
                    x[(p * c + ch) * n + q] += a * lat[(p * r + j) * n + q];
                }
            }
        }
    }
    x
}

fn energy(y: &[C], k: usize, n: usize, kk: usize) -> f64 {
    y[kk * n..(kk + 1) * n]
        .iter()
        .map(|z| f64::from(z.norm_sqr()))
        .sum::<f64>()
        / k as f64
}

#[test]
fn compression_bases_are_orthonormal_ordered_and_thread_independent() {
    let (s, c, h, w, k) = (2, 8, 16, 24, 3);
    let x = low_rank(s, c, h * w, 3, 1e-3);
    let mut first = vec![C::default(); s * c * k];
    for t in [1, 3, 4] {
        let mut b = vec![C::default(); s * c * k];
        fit_bases_threads(
            Planes::Complex(&x),
            (s, c, h, w),
            k,
            None,
            Solver::Svd,
            &mut b,
            t,
        )
        .unwrap();
        if t == 1 {
            first.clone_from(&b);
        }
        assert_eq!(b, first);
    }
    let mut e = vec![C::default(); s * c * k];
    fit_bases_threads(
        Planes::Complex(&x),
        (s, c, h, w),
        k,
        None,
        Solver::Eigh,
        &mut e,
        1,
    )
    .unwrap();
    for p in 0..s {
        for j in 0..k {
            for ch in 0..c {
                assert_eq!(first[(p * c + ch) * k + j], e[(p * c + ch) * k + k - 1 - j]);
            }
            for j2 in 0..k {
                let g: Complex<f64> = (0..c)
                    .map(|ch| {
                        let (a, b) = (first[(p * c + ch) * k + j], first[(p * c + ch) * k + j2]);
                        Complex::new(f64::from(a.re), -f64::from(a.im))
                            * Complex::new(b.re.into(), b.im.into())
                    })
                    .sum();
                assert!(
                    crate::kernels::math::exact::cabs(g - if j == j2 { 1.0 } else { 0.0 }) < 1e-6
                );
            }
            assert!(first[(p * c) * k + j].im == 0.0 && first[(p * c) * k + j].re > 0.0);
        }
    }
    let mut y = vec![C::default(); s * k * h * w];
    apply_bases_threads(
        Planes::Complex(&x),
        (s, c, h * w),
        &first,
        k,
        PlanesMut::Complex(&mut y),
        2,
    )
    .unwrap();
    let total: f64 = x[..c * h * w].iter().map(|z| f64::from(z.norm_sqr())).sum();
    let kept: f64 = (0..k).map(|kk| energy(&y, 1, h * w, kk)).sum();
    assert!(
        (kept / total - 1.0).abs() < 1e-4,
        "rank-3 data keeps its energy: {}",
        kept / total
    );
    assert!(energy(&y, 1, h * w, 0) > energy(&y, 1, h * w, 1));
}

#[test]
fn compression_degenerate_cases() {
    let (h, w) = (8, 8);
    let one = noise(h * w, 4);
    let mut b = vec![C::default(); 1];
    fit_bases_threads(
        Planes::Complex(&one),
        (1, 1, h, w),
        1,
        Some(4),
        Solver::Svd,
        &mut b,
        1,
    )
    .unwrap();
    assert_eq!(b[0], C::new(1.0, 0.0));
    let x = low_rank(1, 6, h * w, 2, 0.0);
    let mut b = vec![C::default(); 6 * 4];
    fit_bases_threads(
        Planes::Complex(&x),
        (1, 6, h, w),
        4,
        None,
        Solver::Svd,
        &mut b,
        1,
    )
    .unwrap();
    assert!(b.iter().all(|z| z.re.is_finite() && z.im.is_finite()));
    assert!(
        fit_bases_threads(
            Planes::Complex(&x),
            (1, 6, h, w),
            7,
            None,
            Solver::Svd,
            &mut b,
            1
        )
        .is_err()
    );
    let mut bad = x.clone();
    bad[5] = C::new(f32::NAN, 0.0);
    assert!(
        fit_bases_threads(
            Planes::Complex(&bad),
            (1, 6, h, w),
            4,
            None,
            Solver::Svd,
            &mut b,
            1
        )
        .is_err()
    );
    assert_eq!(band(10, 4, Some(3)), 16..28);
    assert_eq!(band(10, 4, Some(12)), 0..40);
    assert!(Solver::parse("qr").is_err());
}

#[test]
fn unit_rss_and_sense_match_their_definitions() {
    let (pre, c, post) = (2, 5, 300);
    let maps = noise(pre * c * post, 7);
    let img = noise(pre * c * post, 8);
    let mut u = vec![C::default(); maps.len()];
    unit_coil_rss_threads(&maps, (pre, c, post), 1e-8f32, &mut u, 3).unwrap();
    for p in 0..pre {
        for q in 0..post {
            let ss: f32 = (0..c).map(|ch| u[(p * c + ch) * post + q].norm_sqr()).sum();
            assert!((ss - 1.0).abs() < 1e-5);
        }
    }
    let mut out = vec![C::default(); pre * post];
    sense_floor_threads(&img, &maps, (pre, c, post), (1, post, 1), 0.0, &mut out, 2).unwrap();
    for p in 0..pre {
        for q in 0..post {
            let (mut num, mut den) = (Complex::<f64>::default(), 0f64);
            for ch in 0..c {
                let i = (p * c + ch) * post + q;
                let s = Complex::new(f64::from(maps[i].re), f64::from(maps[i].im));
                num += s.conj() * Complex::new(f64::from(img[i].re), f64::from(img[i].im));
                den += s.norm_sqr();
            }
            let want = num / den;
            let got = out[p * post + q];
            assert!(
                crate::kernels::math::exact::cabs(
                    Complex::new(f64::from(got.re), f64::from(got.im)) - want
                ) < 1e-5 * crate::kernels::math::exact::cabs(want).max(1.0)
            );
        }
    }
    let real = vec![2f32; c * 4];
    let mut ru = vec![0f32; c * 4];
    unit_coil_rss_threads(&real, (1, c, 4), 1e-8, &mut ru, 1).unwrap();
    assert!(
        ru.iter()
            .all(|&v| (v - 1.0 / (c as f32).sqrt()).abs() < 1e-6)
    );
}

#[test]
fn band_is_the_former_hand_window_for_every_n_and_k() {
    // the hand-written window `band` replaced, kept here as the oracle
    let hand = |h: usize, w: usize, l: Option<usize>| match l {
        Some(l) if l < h => (h / 2 - l / 2) * w..(h / 2 - l / 2 + l) * w,
        _ => 0..h * w,
    };
    for h in 0..=64 {
        for w in [1, 3] {
            assert_eq!(band(h, w, None), hand(h, w, None));
            for l in 0..=64 {
                assert_eq!(band(h, w, Some(l)), hand(h, w, Some(l)), "h={h} l={l}");
            }
        }
    }
}
