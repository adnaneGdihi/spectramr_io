//! The `espirit` and `rss` branches of `calibrated`, the method table and the resize of
//! `finish_threads`: rss against `estimate_csm_rss` written as a direct sum in float64, ESPIRiT
//! against `espirit_threads` on the owner's window, and planted departures (another taper, the other
//! window placement).

use super::calibrated::{Calibrated, METHODS, Method, calibrated_threads, finish_threads};
use super::csm_rss::RSS_EPS;
use super::espirit::espirit_threads;
use super::tests_power_iter::phantom;
use num_complex::Complex;

type C32 = Complex<f32>;
type C64 = Complex<f64>;
/// The weight of a bin from its offset from DC and the window's width.
type Taper = fn(f64, f64) -> f64;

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
    calibrated_threads(k, shape, c, &mut out, 3).unwrap();
    out
}

/// `estimate_csm_rss` then `unit_coil_rss` in float64: the sum over the window's bins, each under
/// `weight` per axis.
fn rss_ref(k: &[C32], [b, c, h, w]: [usize; 4], acs: usize, weight: Taper) -> Vec<C64> {
    let axis = |n: usize| -> Vec<(usize, i64, f64)> {
        let a = acs.min(n);
        (0..a)
            .map(|i| {
                let off = i as i64 - (a / 2) as i64;
                let bin = (n / 2) as i64 + off;
                (bin as usize, off, weight(off as f64, a as f64))
            })
            .collect()
    };
    let wave = |off: i64, at: usize, n: usize| {
        let turns = (off * (at as i64 - (n / 2) as i64)) as f64 / n as f64;
        C64::from_polar(1.0 / (n as f64).sqrt(), std::f64::consts::TAU * turns)
    };
    let (rows, cols) = (axis(h), axis(w));
    let mut out = vec![C64::default(); k.len()];
    for bi in 0..b {
        for (y, x) in (0..h * w).map(|p| (p / w, p % w)) {
            let v: Vec<C64> = (0..c)
                .map(|ci| {
                    let plane = &k[(bi * c + ci) * h * w..][..h * w];
                    rows.iter()
                        .map(|&(r, oy, a)| {
                            let line: C64 = cols
                                .iter()
                                .map(|&(q, ox, e)| {
                                    let z = plane[r * w + q];
                                    C64::new(z.re as f64, z.im as f64) * wave(ox, x, w) * e
                                })
                                .sum();
                            line * wave(oy, y, h) * a
                        })
                        .sum()
                })
                .collect();
            let norm = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>();
            let root = norm(&v).sqrt() + RSS_EPS;
            let v: Vec<C64> = v.iter().map(|z| z / root).collect();
            let unit = (norm(&v) + 1e-8).sqrt();
            for (ci, z) in v.iter().enumerate() {
                out[((bi * c + ci) * h + y) * w + x] = z / unit;
            }
        }
    }
    out
}

fn hann(off: f64, n: f64) -> f64 {
    0.5 + 0.5 * (std::f64::consts::TAU * off / n).cos()
}

fn err(a: &[C32], b: &[C64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (C64::new(x.re as f64, x.im as f64) - y).norm())
        .fold(0.0, f64::max)
}

#[test]
fn rss_matches_the_owner_in_float64() {
    for (shape, acs) in [
        ([2, 4, 24, 20], 12),
        ([1, 3, 21, 17], 9),
        ([1, 2, 16, 31], 7),
        ([1, 2, 8, 5], 24),
    ] {
        let k = phantom(shape);
        let got = run(&k, shape, &cal(Method::Rss, acs));
        let e = err(&got, &rss_ref(&k, shape, acs, hann));
        assert!(e < 2e-5, "{shape:?}: {e}");
        let planted: [(&str, Taper); 2] = [
            ("no taper", |_, _| 1.0),
            ("half a bin off DC", |o, n| hann(o + 0.5, n)),
        ];
        for (name, weight) in planted {
            let e = err(&got, &rss_ref(&k, shape, acs, weight));
            assert!(e > 1e-3, "{shape:?} {name}: {e}");
        }
    }
}

#[test]
fn rss_sees_the_window_only_and_no_thread_count() {
    let shape = [2, 3, 20, 18];
    let k = phantom(shape);
    let c = cal(Method::Rss, 6);
    let got = run(&k, shape, &c);
    let mut far = k.clone();
    for (i, z) in far.iter_mut().enumerate() {
        if !(7..13).contains(&(i / 18 % 20)) || !(6..12).contains(&(i % 18)) {
            *z = C32::new(1e3, -1e3);
        }
    }
    assert_eq!(got, run(&far, shape, &c));
    let mut one = got.clone();
    calibrated_threads(&k, shape, &c, &mut one, 1).unwrap();
    assert_eq!(got, one);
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
    let r = calibrated_threads(&k, [1, 2, 16, 16], &cal(Method::Espirit, 8), &mut out, 1);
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
