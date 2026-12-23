//! ESPIRiT: thread independence, the one-coil closed form, refusals, non-finite input.

use super::espirit::{Espirit, espirit_threads};
use num_complex::Complex;

const E: Espirit = Espirit {
    kernel_size: 4,
    sigma_threshold: 0.02,
    eigen_threshold: 0.9,
    phase_ref_coil: 0,
    max_n_keep: None,
};

/// Smooth coil profiles over a disc in k-space (DC at the centre), by direct DFT.
fn kspace(c: usize, h: usize, w: usize) -> Vec<Complex<f32>> {
    let mut img = vec![Complex::<f64>::default(); c * h * w];
    for ch in 0..c {
        let a = ch as f64 * 2.1;
        for y in 0..h {
            for x in 0..w {
                let (fy, fx) = (y as f64 / h as f64 - 0.5, x as f64 / w as f64 - 0.5);
                let inside = fy * fy + fx * fx < 0.12;
                let s = (-(fy - 0.4 * a.cos()).powi(2) - (fx - 0.4 * a.sin()).powi(2)).exp();
                img[(ch * h + y) * w + x] =
                    Complex::from_polar(s * f64::from(u8::from(inside)), a + fx);
            }
        }
    }
    let mut k = vec![Complex::<f32>::default(); c * h * w];
    for ch in 0..c {
        for (u, v) in (0..h).flat_map(|u| (0..w).map(move |v| (u, v))) {
            let mut z = Complex::<f64>::default();
            for (y, x) in (0..h).flat_map(|y| (0..w).map(move |x| (y, x))) {
                let t = -2.0
                    * std::f64::consts::PI
                    * ((u as f64 - (h / 2) as f64) * (y as f64 - (h / 2) as f64) / h as f64
                        + (v as f64 - (w / 2) as f64) * (x as f64 - (w / 2) as f64) / w as f64);
                z += img[(ch * h + y) * w + x] * Complex::from_polar(1.0, t);
            }
            let z = z / ((h * w) as f64).sqrt();
            k[(ch * h + u) * w + v] = Complex::new(z.re as f32, z.im as f32);
        }
    }
    k
}

#[test]
fn bitwise_at_any_thread_count_and_phase_canonical() {
    let (c, h, w) = (3, 20, 16);
    let k = kspace(c, h, w);
    let mut first = vec![Complex::default(); c * h * w];
    let kept = espirit_threads(&k, (c, h, w), 2..18, 2..14, &E, &mut first, 1).unwrap();
    assert!(kept >= 1);
    for t in [2, 3, 7] {
        let mut m = vec![Complex::default(); c * h * w];
        assert_eq!(
            espirit_threads(&k, (c, h, w), 2..18, 2..14, &E, &mut m, t).unwrap(),
            kept
        );
        assert!(
            m.iter()
                .zip(&first)
                .all(|(a, b)| a.re.to_bits() == b.re.to_bits() && a.im.to_bits() == b.im.to_bits())
        );
    }
    for p in 0..h * w {
        let z = first[p];
        assert!(z.im == 0.0 && z.re >= 0.0);
        let n2: f32 = (0..c).map(|ch| first[ch * h * w + p].norm_sqr()).sum();
        assert!(n2 <= 1.0 + 1e-5);
    }
}

/// `max |maps_mkl - maps|` (complex64 maps, magnitudes <= 1), MKL `zherk` + `zheevr` calibration
/// against the hand-written Gram and eigh; measured 0 in this PR (the float64 differences do not
/// survive the complex64 rounding), so the bound allows a few float32 ulps at magnitude 1.
#[cfg(feature = "mkl")]
const MKL_MAPS_TOL: f32 = 1e-6;

#[cfg(feature = "mkl")]
#[test]
fn mkl_calibration_gives_the_hand_written_maps() {
    use super::espirit::espirit_threads_native;
    for (c, n, ks, acs) in [(3, 20, 4, 2..18), (16, 32, 6, 1..31)] {
        let e = Espirit {
            kernel_size: ks,
            ..E
        };
        let k = kspace(c, n, n);
        let (mut want, mut got) = (
            vec![Complex::default(); c * n * n],
            vec![Complex::default(); c * n * n],
        );
        let kn = espirit_threads_native(&k, (c, n, n), acs.clone(), acs.clone(), &e, &mut want, 4);
        let km = crate::kernels::backend::scoped(true, || {
            espirit_threads(&k, (c, n, n), acs.clone(), acs, &e, &mut got, 4)
        });
        assert_eq!(km.unwrap(), kn.unwrap());
        let d = got.iter().zip(&want).fold(0f32, |m, (a, b)| {
            m.max(crate::kernels::math::exact::cabs(a - b))
        });
        eprintln!("espirit {c} coils, kernel {ks}: max |maps diff| {d:.3e}");
        assert!(d <= MKL_MAPS_TOL, "{d:e}");
    }
}

#[test]
fn one_coil_is_the_soft_weight_alone() {
    let (h, w) = (12, 12);
    let k = kspace(1, h, w);
    let mut m = vec![Complex::default(); h * w];
    espirit_threads(&k, (1, h, w), 0..12, 0..12, &E, &mut m, 2).unwrap();
    assert!(m.iter().all(|z| z.im == 0.0 && (0.0..=1.0).contains(&z.re)));
    assert!(m.iter().any(|z| z.re > 0.5));
}

#[test]
fn refuses_rank_deficient_calibration_bad_settings_and_non_finite_data() {
    let (c, h, w) = (3, 20, 16);
    let mut k = kspace(c, h, w);
    let mut m = vec![Complex::default(); c * h * w];
    let err = espirit_threads(&k, (c, h, w), 6..12, 6..12, &E, &mut m, 1).unwrap_err();
    assert!(format!("{err}").contains("rank-deficient"));
    let bad = Espirit {
        phase_ref_coil: 3,
        ..E
    };
    assert!(espirit_threads(&k, (c, h, w), 2..18, 2..14, &bad, &mut m, 1).is_err());
    let bad = Espirit {
        eigen_threshold: f64::NAN,
        ..E
    };
    assert!(espirit_threads(&k, (c, h, w), 2..18, 2..14, &bad, &mut m, 1).is_err());
    k[(h / 2) * w + w / 2] = Complex::new(f32::NAN, 0.0);
    assert!(espirit_threads(&k, (c, h, w), 2..18, 2..14, &E, &mut m, 2).is_err());
    k[(h / 2) * w + w / 2] = Complex::new(f32::INFINITY, 0.0);
    assert!(espirit_threads(&k, (c, h, w), 2..18, 2..14, &E, &mut m, 2).is_err());
}
