//! The `espirit` and `rss` branches of `calibrated`, the method table and the resize of
//! `finish_threads`: rss against a float64 transcription of `estimate_csm_rss`, ESPIRiT against
//! `espirit_threads` on the owner's window, and planted departures (the other crop, the other
//! window placement, `align_corners=True`).

use super::calibrated::{Calibrated, METHODS, Method, calibrated_threads, finish_threads};
use super::csm_rss::{RSS_EPS, rss_crop};
use super::espirit::espirit_threads;
use super::tests_power_iter::phantom;
use crate::kernels::fft::{Dir, fft2c_into};
use num_complex::Complex;

type C32 = Complex<f32>;
type C64 = Complex<f64>;

fn cal(method: Method, acs: usize) -> Calibrated {
    Calibrated {
        method,
        acs: (acs, acs),
        log_scaled: false,
        kernel_size: 6,
        eigen_threshold: 0.95,
        eps: 1e-8,
    }
}

fn run(k: &[C32], shape: [usize; 4], c: &Calibrated) -> Vec<C32> {
    let mut out = vec![C32::default(); k.len()];
    calibrated_threads(k, shape, &[], c, &mut out, 3).unwrap();
    out
}

/// `interpolate(align_corners=False)` taps of one axis in float64.
fn taps(n_in: usize, n_out: usize, corners: bool) -> Vec<(usize, usize, f64)> {
    (0..n_out)
        .map(|i| {
            let r = if corners {
                i as f64 * (n_in - 1) as f64 / (n_out - 1) as f64
            } else {
                ((i as f64 + 0.5) * n_in as f64 / n_out as f64 - 0.5).max(0.0)
            };
            let i0 = (r.floor() as usize).min(n_in - 1);
            (i0, (i0 + 1).min(n_in - 1), (r - i0 as f64).clamp(0.0, 1.0))
        })
        .collect()
}

/// `estimate_csm_rss` then `unit_coil_rss` in float64 on a `half`-wide crop.
fn rss_ref(k: &[C32], [b, c, h, w]: [usize; 4], half: usize, corners: bool) -> Vec<C64> {
    let mut img = vec![C32::default(); k.len()];
    fft2c_into(k, &mut img, (h, w, 1), Dir::Inverse, 1).unwrap();
    let (r0, c0, n) = (h / 2 - half, w / 2 - half, 2 * half);
    let (ty, tx) = (taps(n, h, corners), taps(n, w, corners));
    let mut out = vec![C64::default(); k.len()];
    for bi in 0..b {
        let at = |ci: usize, y: usize, x: usize| {
            let z = img[((bi * c + ci) * h + r0 + y) * w + c0 + x];
            C64::new(z.re as f64, z.im as f64)
        };
        let s = |ci: usize, y: usize, x: usize| {
            let root: f64 = (0..c).map(|d| at(d, y, x).norm_sqr()).sum::<f64>().sqrt();
            at(ci, y, x) / (root + RSS_EPS)
        };
        for y in 0..h {
            for x in 0..w {
                let ((y0, y1, a), (x0, x1, e)) = (ty[y], tx[x]);
                let v: Vec<C64> = (0..c)
                    .map(|ci| {
                        (s(ci, y0, x0) * (1.0 - e) + s(ci, y0, x1) * e) * (1.0 - a)
                            + (s(ci, y1, x0) * (1.0 - e) + s(ci, y1, x1) * e) * a
                    })
                    .collect();
                let root = (v.iter().map(|z| z.norm_sqr()).sum::<f64>() + 1e-8).sqrt();
                for (ci, z) in v.iter().enumerate() {
                    out[((bi * c + ci) * h + y) * w + x] = z / root;
                }
            }
        }
    }
    out
}

fn err(a: &[C32], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (C64::new(x.re as f64, x.im as f64) - y).norm())
        .fold(0.0, f64::max)
}

#[test]
fn rss_matches_the_owner_in_float64() {
    for shape in [
        [2, 4, 64, 48],
        [1, 3, 21, 17],
        [1, 2, 8, 6],
        [1, 4, 100, 90],
    ] {
        let k = phantom(shape);
        let got = run(&k, shape, &cal(Method::Rss, 24));
        let half = rss_crop(shape[2], shape[3]).unwrap().0.len() / 2;
        let e = err(&got, &rss_ref(&k, shape, half, false));
        assert!(e < 2e-5, "{shape:?}: {e}");
        // planted: one line more in the crop, and align_corners=True
        if half > 1 {
            assert!(
                err(&got, &rss_ref(&k, shape, half - 1, false)) > 1e-3,
                "{shape:?} crop"
            );
        }
        assert!(
            err(&got, &rss_ref(&k, shape, half, true)) > 1e-3,
            "{shape:?} corners"
        );
    }
    assert!(rss_crop(3, 40).is_err());
}

#[test]
fn espirit_is_espirit_threads_on_the_owners_window_then_unit_rss() {
    let shape = [2, 4, 40, 36];
    let k = phantom(shape);
    let got = run(&k, shape, &cal(Method::Espirit, 25));
    let e = cal(Method::Espirit, 25).espirit();
    let chw = 4 * 40 * 36;
    let mut maps = vec![C32::default(); k.len()];
    let mut planted = maps.clone();
    for i in 0..2 {
        let (ki, s) = (&k[i * chw..][..chw], i * chw..(i + 1) * chw);
        espirit_threads(ki, (4, 40, 36), 8..33, 6..31, &e, &mut maps[s.clone()], 1).unwrap();
        // (n - a) // 2 places the odd block one line earlier
        espirit_threads(ki, (4, 40, 36), 7..32, 5..30, &e, &mut planted[s], 1).unwrap();
    }
    let mut want = vec![C32::default(); k.len()];
    finish_threads(&maps, shape, [40, 36], 1e-8, &mut want, 1).unwrap();
    assert_eq!(got, want);
    finish_threads(&planted.clone(), shape, [40, 36], 1e-8, &mut planted, 1).unwrap();
    assert_ne!(got, planted);
}

#[test]
fn espirit_refuses_complex128() {
    let k: Vec<C64> = phantom([1, 2, 16, 16])
        .iter()
        .map(|z| C64::new(z.re as f64, z.im as f64))
        .collect();
    let mut out = vec![C64::default(); k.len()];
    let r = calibrated_threads(
        &k,
        [1, 2, 16, 16],
        &[],
        &cal(Method::Espirit, 8),
        &mut out,
        1,
    );
    assert!(r.unwrap_err().to_string().contains("complex64"));
}

#[test]
fn the_method_table_is_the_only_names() {
    for &(name, m) in METHODS {
        assert_eq!(Method::named(name).unwrap(), m);
    }
    for bad in ["pinn", "file", "none", "acs_hanning", "Power_iter"] {
        let e = Method::named(bad).unwrap_err().to_string();
        assert!(e.contains(bad) && e.contains("power_iter"), "{e}");
    }
}

#[test]
fn finish_resizes_then_normalises() {
    let shape = [1, 3, 12, 10];
    let maps: Vec<C32> = (0..360)
        .map(|i| C32::new(1.0 + (i % 7) as f32, (i % 5) as f32))
        .collect();
    let mut out = vec![C32::default(); 3 * 20 * 16];
    finish_threads(&maps, shape, [20, 16], 1e-8, &mut out, 2).unwrap();
    for p in 0..20 * 16 {
        let s: f32 = (0..3).map(|c| out[c * 320 + p].norm_sqr()).sum();
        assert!((s - 1.0).abs() < 1e-5, "{s}");
    }
    assert!(finish_threads(&maps, shape, [20, 16], -1.0, &mut out, 1).is_err());
}
