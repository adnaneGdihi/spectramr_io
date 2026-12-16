//! `toeplitz.rs` against the exact `A^H W A` and against the direct pair it replaces.

use super::ops::{adjoint_into, forward_into};
use super::plan::{Geometry, Plan};
use super::tests::{complex, noise, nudft, rel_peak, traj};
use super::toeplitz::{Toeplitz, apply_khat_into};
use num_complex::Complex;

type C32 = Complex<f32>;
type C64 = Complex<f64>;

/// Of the output's peak, against the exact operator in float64 (measured <= 3.6e-6).
const EXACT_RTOL: f64 = 2e-5;
/// Of the output's peak, against `forward_into` then the weighted `adjoint_into`, whose own error
/// against the exact operator reaches 2.3e-5 (measured <= 2.2e-5; the owner's `ToepNufft`
/// against its own direct pair: 1.6e-5).
const DIRECT_RTOL: f64 = 1e-4;

/// `sum_j w_j y_j exp(+i k_j . (n - c))` in float64 with `y = A x` exact.
fn exact_normal(
    x: &[C32],
    (n0, n1): (usize, usize),
    k0: &[f32],
    k1: &[f32],
    w: &[f32],
) -> Vec<C64> {
    let y = nudft(x, (n0, n1), k0, k1);
    let (c0, c1) = ((n0 / 2) as f64, (n1 / 2) as f64);
    (0..n0 * n1)
        .map(|p| {
            let (i, j) = ((p / n1) as f64 - c0, (p % n1) as f64 - c1);
            y.iter().zip(w).zip(k0.iter().zip(k1)).fold(
                C64::new(0.0, 0.0),
                |acc, ((v, &wj), (&a, &b))| {
                    let ph = f64::from(a) * i + f64::from(b) * j;
                    acc + v * f64::from(wj) * C64::from_polar(1.0, ph)
                },
            )
        })
        .collect()
}

fn direct(plan: &Plan, x: &[C32], w: &[f32], t: usize) -> Vec<C32> {
    let items = x.len() / plan.geo.image_len();
    let mut y = vec![C32::new(0.0, 0.0); items * plan.samples()];
    forward_into(plan, x, &mut y, t).unwrap();
    let mut out = vec![C32::new(0.0, 0.0); x.len()];
    adjoint_into(plan, &y, Some(w), &mut out, t).unwrap();
    out
}

fn as64(v: &[C32]) -> Vec<C64> {
    v.iter()
        .map(|c| C64::new(f64::from(c.re), f64::from(c.im)))
        .collect()
}

#[test]
fn toeplitz_is_the_normal_operator_on_odd_and_rectangular_sizes() {
    for (n0, n1, m) in [
        (9, 13, 400),
        (16, 16, 600),
        (15, 12, 500),
        (7, 5, 150),
        (24, 31, 900),
    ] {
        let (k0, k1) = traj(m, 21);
        let w: Vec<f32> = noise(m, 4).into_iter().map(|v| v.abs() + 0.1).collect();
        let geo = Geometry::owner_default(n0, n1).unwrap();
        let op = Toeplitz::new(geo, &k0, &k1, Some(&w), 1).unwrap();
        let x = complex(2 * n0 * n1, 17);
        let mut got = vec![C32::new(0.0, 0.0); x.len()];
        apply_khat_into(op.image(), op.khat(), &x, &mut got, 1).unwrap();
        let plan = Plan::new(geo, &k0, &k1, 1).unwrap();
        let pair = direct(&plan, &x, &w, 1);
        for (item, (g, d)) in got.chunks(n0 * n1).zip(pair.chunks(n0 * n1)).enumerate() {
            let want = exact_normal(&x[item * n0 * n1..][..n0 * n1], (n0, n1), &k0, &k1, &w);
            let (e, p) = (rel_peak(g, &want), rel_peak(d, &want));
            let td = rel_peak(g, &as64(d));
            eprintln!(
                "TOEP {n0}x{n1} item {item}: exact {e:.2e} direct-exact {p:.2e} vs direct {td:.2e}"
            );
            assert!(e < EXACT_RTOL, "{n0}x{n1}: against the exact operator {e}");
            assert!(td < DIRECT_RTOL, "{n0}x{n1}: against the direct pair {td}");
        }
    }
}

#[test]
fn unweighted_kernel_is_the_plain_normal_operator() {
    let (n0, n1, m) = (11, 8, 300);
    let (k0, k1) = traj(m, 2);
    let op = Toeplitz::new(Geometry::owner_default(n0, n1).unwrap(), &k0, &k1, None, 1).unwrap();
    let x = complex(n0 * n1, 3);
    let mut got = vec![C32::new(0.0, 0.0); x.len()];
    apply_khat_into(op.image(), op.khat(), &x, &mut got, 1).unwrap();
    let e = rel_peak(&got, &exact_normal(&x, (n0, n1), &k0, &k1, &vec![1.0; m]));
    assert!(e < EXACT_RTOL, "{e}");
}

#[test]
fn the_kernel_of_real_weights_is_real() {
    // The lag -N cells have no +N partner; filled, they made khat non-Hermitian.
    for (n0, n1, m) in [(12, 10, 500), (9, 13, 400)] {
        let (k0, k1) = traj(m, 5);
        let w: Vec<f32> = noise(m, 7).into_iter().map(|v| v.abs() + 0.1).collect();
        let op = Toeplitz::new(
            Geometry::owner_default(n0, n1).unwrap(),
            &k0,
            &k1,
            Some(&w),
            1,
        )
        .unwrap();
        let peak = op.khat().iter().map(|c| c.norm()).fold(0.0, f32::max);
        let imag = op.khat().iter().map(|c| c.im.abs()).fold(0.0, f32::max);
        assert!(imag < 1e-5 * peak, "{n0}x{n1}: imag {imag} of peak {peak}");
    }
}

#[test]
fn toeplitz_bytes_do_not_depend_on_the_thread_count() {
    // A (2N)^2 grid of 3 MB, so every DFT pass runs threaded at 4.
    let (n0, n1, m) = (200, 120, 20_000);
    let (k0, k1) = traj(m, 8);
    let w: Vec<f32> = noise(m, 1).into_iter().map(f32::abs).collect();
    let geo = Geometry::owner_default(n0, n1).unwrap();
    let x = complex(2 * n0 * n1, 5);
    let run = |t: usize| {
        let op = Toeplitz::new(geo, &k0, &k1, Some(&w), t).unwrap();
        let mut y = vec![C32::new(0.0, 0.0); x.len()];
        apply_khat_into(op.image(), op.khat(), &x, &mut y, t).unwrap();
        y.iter()
            .flat_map(|c| [c.re.to_bits(), c.im.to_bits()])
            .collect::<Vec<_>>()
    };
    assert_eq!(run(1), run(4));
}

#[test]
fn mismatched_buffers_are_refused() {
    let (k0, k1) = traj(50, 1);
    let op = Toeplitz::new(Geometry::owner_default(6, 5).unwrap(), &k0, &k1, None, 1).unwrap();
    let x = complex(31, 1);
    let mut y = vec![C32::new(0.0, 0.0); 31];
    assert!(apply_khat_into(op.image(), op.khat(), &x, &mut y, 1).is_err());
    let x = complex(30, 1);
    let mut y = vec![C32::new(0.0, 0.0); 60];
    assert!(apply_khat_into(op.image(), op.khat(), &x, &mut y, 1).is_err());
    assert!(
        Toeplitz::new(
            Geometry::owner_default(6, 5).unwrap(),
            &k0,
            &k1[..49],
            None,
            1
        )
        .is_err()
    );
    assert!(
        Toeplitz::new(
            Geometry::owner_default(6, 5).unwrap(),
            &k0,
            &k1,
            Some(&[1.0; 3]),
            1
        )
        .is_err()
    );
}

#[test]
fn a_stored_kernel_dft_applies_bitwise_alike() {
    let (n0, n1, m) = (10, 7, 260);
    let (k0, k1) = traj(m, 6);
    let w: Vec<f32> = noise(m, 2).into_iter().map(|v| v.abs() + 0.2).collect();
    let geo = Geometry::owner_default(n0, n1).unwrap();
    let op = Toeplitz::new(geo, &k0, &k1, Some(&w), 1).unwrap();
    let stored = op.khat().to_vec();
    let x = complex(3 * n0 * n1, 9);
    let bits = |v: &[C32]| {
        v.iter()
            .flat_map(|c| [c.re.to_bits(), c.im.to_bits()])
            .collect::<Vec<_>>()
    };
    let (mut a, mut b) = (
        vec![C32::new(0.0, 0.0); x.len()],
        vec![C32::new(0.0, 0.0); x.len()],
    );
    apply_khat_into(op.image(), op.khat(), &x, &mut a, 2).unwrap();
    apply_khat_into((n0, n1), &stored, &x, &mut b, 1).unwrap();
    assert_eq!(bits(&a), bits(&b));
}

#[test]
fn a_kernel_of_the_wrong_grid_is_refused() {
    let khat = vec![C32::new(1.0, 0.0); 4 * 6 * 5];
    let x = complex(30, 1);
    let mut y = vec![C32::new(0.0, 0.0); 30];
    assert!(apply_khat_into((6, 5), &khat, &x, &mut y, 1).is_ok());
    assert!(apply_khat_into((5, 6), &khat[1..], &x, &mut y, 1).is_err());
    assert!(apply_khat_into((0, 5), &[], &[], &mut [], 1).is_err());
    assert!(apply_khat_into((6, 5), &khat[..119], &x, &mut y, 1).is_err());
}
