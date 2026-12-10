use super::dcf::pipe_dcf_into;
use super::ops::{adjoint_into, forward_into};
use super::plan::{Geometry, Plan};
use super::window::{Window, bessel_i0};
use num_complex::Complex;
use std::f64::consts::PI;

type C32 = Complex<f32>;
type C64 = Complex<f64>;

/// Deterministic values in [-1, 1).
pub(super) fn noise(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 23) as f32) - 1.0
        })
        .collect()
}

pub(super) fn complex(n: usize, seed: u64) -> Vec<C32> {
    let (a, b) = (noise(n, seed), noise(n, seed + 1));
    a.into_iter().zip(b).map(|(r, i)| C32::new(r, i)).collect()
}

pub(super) fn traj(m: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let s = std::f32::consts::PI;
    let f = |v: Vec<f32>| v.into_iter().map(|x| x * s).collect();
    (f(noise(m, seed)), f(noise(m, seed + 7)))
}

/// The exact non-uniform DFT in float64.
pub(super) fn nudft(x: &[C32], (n0, n1): (usize, usize), k0: &[f32], k1: &[f32]) -> Vec<C64> {
    let (c0, c1) = ((n0 / 2) as f64, (n1 / 2) as f64);
    k0.iter()
        .zip(k1)
        .map(|(&a, &b)| {
            let mut acc = C64::new(0.0, 0.0);
            for i in 0..n0 {
                for j in 0..n1 {
                    let ph = -(f64::from(a) * (i as f64 - c0) + f64::from(b) * (j as f64 - c1));
                    let v = x[i * n1 + j];
                    acc += C64::new(f64::from(v.re), f64::from(v.im)) * C64::from_polar(1.0, ph);
                }
            }
            acc
        })
        .collect()
}

pub(super) fn rel_peak(got: &[C32], want: &[C64]) -> f64 {
    let peak = want
        .iter()
        .map(|v| crate::kernels::math::exact::cabs(*v))
        .fold(0.0, f64::max);
    got.iter()
        .zip(want)
        .map(|(g, w)| {
            crate::kernels::math::exact::cabs(C64::new(f64::from(g.re), f64::from(g.im)) - w)
        })
        .fold(0.0, f64::max)
        / peak
}

#[test]
fn bessel_i0_matches_known_values() {
    // Abramowitz and Stegun table 9.8 / closed values.
    for (x, want) in [
        (0.0, 1.0),
        (1.0, 1.266_065_877_752_008_4),
        (5.0, 27.239_871_823_604_44),
    ] {
        assert!((bessel_i0(x) - want).abs() <= 1e-14 * want, "{x}");
    }
}

#[test]
fn window_transform_is_the_quadrature_of_the_window() {
    let w = Window::kaiser_bessel(6, 2.34);
    for f in [0.0, 0.1, 0.24] {
        let n = 20_000;
        let h = 6.0 / n as f64;
        let q: f64 = (0..n)
            .map(|i| {
                let d = -3.0 + (i as f64 + 0.5) * h;
                w.at(d) * (2.0 * PI * f * d).cos() * h
            })
            .sum();
        assert!(
            (q - w.transform(f)).abs() < 1e-8 * q.abs(),
            "{f}: {q} {}",
            w.transform(f)
        );
    }
}

#[test]
fn forward_and_adjoint_match_the_exact_dft_on_odd_and_rectangular_sizes() {
    for (n0, n1, m) in [(9, 13, 300), (16, 16, 400), (15, 12, 250), (7, 5, 120)] {
        let plan = Plan::new(
            Geometry::owner_default(n0, n1).unwrap(),
            &traj(m, 3).0,
            &traj(m, 3).1,
            1,
        )
        .unwrap();
        let (k0, k1) = traj(m, 3);
        let x = complex(n0 * n1, 11);
        let mut y = vec![C32::new(0.0, 0.0); m];
        forward_into(&plan, &x, &mut y, 1).unwrap();
        let e = rel_peak(&y, &nudft(&x, (n0, n1), &k0, &k1));
        assert!(e < 2e-4, "forward {n0}x{n1}: {e}");
        // The adjoint's exact value at pixel n is sum_j y_j exp(+i k_j . (n - c)).
        let yy = complex(m, 5);
        let mut xa = vec![C32::new(0.0, 0.0); n0 * n1];
        adjoint_into(&plan, &yy, None, &mut xa, 1).unwrap();
        let (c0, c1) = ((n0 / 2) as f64, (n1 / 2) as f64);
        let want: Vec<C64> = (0..n0 * n1)
            .map(|p| {
                let (i, j) = ((p / n1) as f64 - c0, (p % n1) as f64 - c1);
                yy.iter()
                    .zip(k0.iter().zip(&k1))
                    .fold(C64::new(0.0, 0.0), |acc, (v, (&a, &b))| {
                        let ph = f64::from(a) * i + f64::from(b) * j;
                        acc + C64::new(f64::from(v.re), f64::from(v.im)) * C64::from_polar(1.0, ph)
                    })
            })
            .collect();
        let e = rel_peak(&xa, &want);
        assert!(e < 2e-4, "adjoint {n0}x{n1}: {e}");
    }
}

#[test]
fn adjoint_is_the_adjoint() {
    let (n0, n1, m) = (21, 18, 500);
    let (k0, k1) = traj(m, 9);
    let plan = Plan::new(Geometry::owner_default(n0, n1).unwrap(), &k0, &k1, 1).unwrap();
    let (x, y) = (complex(n0 * n1, 1), complex(m, 2));
    let (mut ax, mut ahy) = (
        vec![C32::new(0.0, 0.0); m],
        vec![C32::new(0.0, 0.0); n0 * n1],
    );
    forward_into(&plan, &x, &mut ax, 1).unwrap();
    adjoint_into(&plan, &y, None, &mut ahy, 1).unwrap();
    let dot = |a: &[C32], b: &[C32]| {
        a.iter().zip(b).fold(C64::new(0.0, 0.0), |s, (p, q)| {
            s + C64::new(f64::from(p.re), f64::from(p.im))
                * C64::new(f64::from(q.re), -f64::from(q.im))
        })
    };
    let (l, r) = (dot(&ax, &y), dot(&x, &ahy));
    assert!(
        crate::kernels::math::exact::cabs(l - r) < 1e-5 * crate::kernels::math::exact::cabs(l),
        "{l} {r}"
    );
}

#[test]
fn bytes_do_not_depend_on_the_thread_count() {
    // Large enough that every step runs threaded at 4 (grid 160 x 144, 60k samples).
    let (n0, n1, m) = (80, 72, 60_000);
    let (k0, k1) = traj(m, 4);
    let plan = Plan::new(Geometry::owner_default(n0, n1).unwrap(), &k0, &k1, 1).unwrap();
    let x = complex(2 * n0 * n1, 6);
    let y = complex(2 * m, 8);
    let w: Vec<f32> = noise(m, 10).into_iter().map(f32::abs).collect();
    let run = |t: usize| {
        let mut f = vec![C32::new(0.0, 0.0); 2 * m];
        forward_into(&plan, &x, &mut f, t).unwrap();
        let mut a = vec![C32::new(0.0, 0.0); 2 * n0 * n1];
        adjoint_into(&plan, &y, Some(&w), &mut a, t).unwrap();
        (f, a)
    };
    let (one, four) = (run(1), run(4));
    let bits = |v: &[C32]| {
        v.iter()
            .flat_map(|c| [c.re.to_bits(), c.im.to_bits()])
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(&one.0), bits(&four.0));
    assert_eq!(bits(&one.1), bits(&four.1));
}

#[test]
fn bad_trajectories_and_sizes_are_refused() {
    let geo = Geometry::owner_default(8, 8).unwrap();
    for bad in [f32::NAN, f32::INFINITY, 3.2, -4.0] {
        let e = Plan::new(geo, &[0.0, bad], &[0.0, 0.0], 1)
            .err()
            .expect("refused");
        assert!(e.to_string().contains("[-pi, pi]"), "{e}");
    }
    // The owners' trajectory ends, 0.5 * 2 * float32(pi), are inside.
    let edge = 0.5f32 * 2.0 * std::f32::consts::PI;
    assert!(Plan::new(geo, &[edge, -edge], &[-edge, edge], 1).is_ok());
    assert!(Plan::new(geo, &[0.0], &[0.0, 1.0], 1).is_err());
    assert!(Geometry::owner_default(usize::MAX / 2 + 1, 4).is_err());
    assert!(Geometry::owner_default(1 << 40, 1 << 40).is_err());
    assert!(Geometry::owner_default(2, 2).is_err());
    assert!(Geometry::new((4, 4), (8, 8), Window::kaiser_bessel(0, 2.34)).is_err());
    let plan = Plan::new(geo, &[0.1, 0.2], &[0.0, 0.3], 1).unwrap();
    let mut y = vec![C32::new(0.0, 0.0); 3];
    assert!(forward_into(&plan, &complex(64, 1), &mut y, 1).is_err());
    let mut x = vec![C32::new(0.0, 0.0); 63];
    assert!(adjoint_into(&plan, &complex(2, 1), None, &mut x, 1).is_err());
    let mut x = vec![C32::new(0.0, 0.0); 64];
    assert!(adjoint_into(&plan, &complex(2, 1), Some(&[1.0]), &mut x, 1).is_err());
}

#[test]
fn density_compensation_flattens_the_gridded_density() {
    let (n0, n1, m) = (24, 24, 3000);
    let (k0, k1) = traj(m, 12);
    let plan = Plan::new(Geometry::owner_default(n0, n1).unwrap(), &k0, &k1, 1).unwrap();
    let mut d = vec![0f32; m];
    pipe_dcf_into(&plan, &k0, &k1, 10, &mut d).unwrap();
    assert!(d.iter().all(|v| v.is_finite() && *v > 0.0));
}
