//! `spirit`: its operator against the k-space sum it stands for, the adjoint and the certificate.

use super::calib::Calib;
use super::geometry::calibration_block;
use super::spirit_op::{Spirit, kernels};
use super::tests::{H, W, lines, predictable, run, shape};
use crate::core::meta::Meta;
use crate::solvers::ops::Operator;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::solvers::tests::{C64, draw, inner, least_squares, off, wide};

const C: usize = 4;
const N: usize = C * H * W;

fn built(y: &[C32], mask: &[f32], free: bool) -> Vec<C32> {
    let s = CpuSpace::new(1, 2);
    let coils = shape(1, 1).coils;
    let g = kernels(&s, coils, &CpuVector::In(y), (mask, 1), (3, 3), 0.01).unwrap();
    let others: Vec<f32> = mask.iter().map(|v| 1.0 - v).collect();
    let weights = free.then(|| (CpuWeights::In(&others), shape(1, 1).mask));
    let mut a = Spirit::new(&s, coils, g, weights).unwrap();
    let (x, z) = (draw(21, N), draw(22, N));
    let (x_in, z_in) = (CpuVector::In(&x), CpuVector::In(&z));
    let mut ax = s.vector(N).unwrap();
    a.forward(&s, &x_in, &mut ax).unwrap();
    let mut atz = s.vector(N).unwrap();
    a.adjoint(&s, &z_in, &mut atz).unwrap();
    let (left, right) = (inner(ax.get(), &z), inner(&x, atz.get()));
    assert!((left - right).norm() < 1e-5 * left.norm(), "{left} {right}");
    let mut normal = s.vector(N).unwrap();
    a.normal(&s, &x_in, &mut normal).unwrap();
    let mut both = s.vector(N).unwrap();
    a.adjoint(&s, &ax, &mut both).unwrap();
    assert!(off(normal.get(), both.get()) < 1e-5);
    ax.get().to_vec()
}

/// `(G - I) x` from the FFT is the periodic sum `sum_{c', d} w_c[c', d] x_c'(r + d) - x_c(r)`,
/// with the weights from an elimination of their own.
#[test]
fn the_operator_is_the_kspace_sum_of_its_kernels_and_has_its_adjoint() {
    let (y, mask) = (predictable(31), lines(2, 12));
    let c = Calib {
        coils: C,
        plane: (H, W),
        window: (3, 3),
        block: calibration_block(&mask, (H, W), (5, 5)),
    };
    built(&y, &mask, true);
    let got = built(&y, &mask, false);
    let x = draw(21, N);
    let columns: Vec<(usize, usize)> = (0..9).flat_map(|t| (0..C).map(move |k| (t, k))).collect();
    let mut want = vec![C32::default(); N];
    for target in 0..C {
        let used: Vec<_> = columns.iter().filter(|&&q| q != (4, target)).collect();
        let sample = |k: usize, t: usize, r: usize| y[k * H * W + c.origin(r) + c.offset(t)];
        let a: Vec<Vec<C64>> = (0..c.equations())
            .map(|r| used.iter().map(|&&(t, k)| wide(&sample(k, t, r))).collect())
            .collect();
        let b: Vec<C32> = (0..c.equations()).map(|r| sample(target, 4, r)).collect();
        let n = used.len();
        let load: f64 = (0..n * n)
            .map(|e| {
                a.iter()
                    .map(|r| r[e / n].conj() * r[e % n])
                    .sum::<C64>()
                    .norm_sqr()
            })
            .sum::<f64>()
            .sqrt()
            * 0.01
            / n as f64;
        let w = least_squares(&a, &b, load);
        for i in 0..H {
            for j in 0..W {
                let mut sum = -x[target * H * W + i * W + j];
                for (&&(t, k), w) in used.iter().zip(&w) {
                    let (p, q) = ((i + H + t / 3 - 1) % H, (j + W + t % 3 - 1) % W);
                    sum += w * x[k * H * W + p * W + q];
                }
                want[target * H * W + i * W + j] = sum;
            }
        }
    }
    let err = off(&got, &want);
    assert!(err < 1e-5, "{err}");
}

fn sampled(x: &[C32], mask: &[f32]) -> Vec<C32> {
    (x.iter().enumerate())
        .map(|(e, &v)| v * mask[e % (H * W)])
        .collect()
}

#[test]
fn spirit_keeps_the_samples_and_solves_its_normal_equations() {
    let (full, mask) = (predictable(11), lines(2, 12));
    let y = sampled(&full, &mask);
    let opts = [
        ("lam", Meta::Float(1e-8)),
        ("max_iter", Meta::Int(200)),
        ("tol", Meta::Float(1e-6)),
    ];
    let (x, stats) = run("spirit", (&y, &mask), &opts, 3).unwrap();
    for (e, (a, b)) in x.iter().zip(&y).enumerate() {
        if mask[e % (H * W)] == 1.0 {
            assert_eq!(
                (a.re.to_bits(), a.im.to_bits()),
                (b.re.to_bits(), b.im.to_bits())
            );
        }
    }
    let err = off(&x, &full);
    let zero = off(&y, &full);
    println!("spirit on predictable k-space: {err:.2e} (zero-filled {zero:.2e}), {stats:?}");
    assert!(err < 0.1 * zero);
    // Unsampled input is not read.
    let dirty: Vec<C32> = (y.iter().enumerate())
        .map(|(e, &v)| {
            if mask[e % (H * W)] == 1.0 {
                v
            } else {
                C32::new(7.0, -3.0)
            }
        })
        .collect();
    assert_eq!(run("spirit", (&dirty, &mask), &opts, 1).unwrap().0, x);
    // With a weighted data term the samples move, the less the heavier it is.
    let soft = |w: f64| {
        let mut o = opts.to_vec();
        o.push(("dc_weight", Meta::Float(w)));
        let x = run("spirit", (&y, &mask), &o, 2).unwrap().0;
        off(&sampled(&x, &mask), &y)
    };
    let (light, heavy) = (soft(1e-2), soft(1e2));
    assert!(heavy < light && heavy > 0.0, "{heavy} {light}");
}

#[test]
fn a_spirit_item_has_the_same_bits_alone_and_in_a_batch() {
    let y: Vec<C32> = [draw(1, N), draw(2, N), predictable(5)].concat();
    let each = [lines(2, 12), lines(3, 12), lines(2, 10)];
    let (all, _) = run("spirit", (&y, &each.concat()), &[], 4).unwrap();
    for i in 0..3 {
        let alone = run("spirit", (&y[i * N..(i + 1) * N], &each[i]), &[], 1).unwrap();
        assert_eq!(alone.0, all[i * N..(i + 1) * N], "item {i}");
    }
    let t = run("spirit", (&y[..N], &lines(2, 4)), &[], 1).unwrap_err();
    assert!(t.to_string().contains("windows of 5 x 5"), "{t}");
    let t = run(
        "spirit",
        (&y[..N], &each[0]),
        &[("window_w", Meta::Int(4))],
        1,
    )
    .unwrap_err();
    assert!(t.to_string().contains("window_w must be odd"), "{t}");
}

/// Nothing to calibrate on: refused.
#[test]
fn an_empty_mask_is_refused() {
    let zero = vec![C32::default(); N];
    for name in ["grappa", "spirit"] {
        let none = vec![0.0; H * W];
        assert!(run(name, (&zero, &none), &[], 1).is_err(), "{name}");
    }
}

/// Nothing measured is never a quiet success.
#[test]
#[ignore = "the shared run path that reports no_signal (feat/solvers-tidy) is not merged yet"]
fn an_all_zero_item_has_no_signal() {
    let zero = vec![C32::default(); N];
    let soft: &[(&str, Meta)] = &[("dc_weight", Meta::Float(1.0))];
    for (name, params) in [("grappa", &[][..]), ("spirit", &[]), ("spirit", soft)] {
        let (_, stats) = run(name, (&zero, &lines(2, 12)), params, 1).unwrap();
        assert_eq!(stats[0], 4.0, "{name}: {stats:?}");
    }
}
