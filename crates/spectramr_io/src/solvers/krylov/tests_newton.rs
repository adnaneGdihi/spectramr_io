//! The record of `prox_newton_l1_wavelet_tv` against its objective in float64.

use crate::core::meta::Meta;
use crate::solvers::check::{hard, solver};
use crate::solvers::methods::{STATS, Stat};
use crate::solvers::run_cpu::solve;
use crate::solvers::space::{C32, status};
use crate::solvers::tests::certificate::{apply, back};
use crate::solvers::tests::{C64, Problem, wide};

/// `L ||x - prox(x - g / L)|| / ||A^H y||` of the composite objective, in float64.
#[test]
fn proximal_newton_reports_the_gradient_mapping_of_its_objective() {
    let p = Problem::new((1, 3, 1), (16, 16));
    let m = solver("prox_newton_l1_wavelet_tv").unwrap();
    let shape = p.shape();
    for (iterations, state) in [(1, status::MAX_ITER), (12, status::CONVERGED)] {
        let given = [
            ("lam".to_string(), Meta::Float(0.02)),
            ("lam_tv".to_string(), Meta::Float(0.01)),
            ("wavelet".to_string(), Meta::Str("haar".into())),
            ("max_iter".to_string(), Meta::Int(iterations)),
        ];
        let q = hard(m, &shape, &given).unwrap();
        let mut x = vec![C32::default(); 256];
        let r = solve(m.name, &shape, &q, &p.slices(), vec![&mut x], 1).unwrap();
        let at = |k: Stat| r[k as usize * r.len() / STATS.len()];
        assert_eq!(at(Stat::Status), state, "residual {:e}", at(Stat::Residual));
        let x: Vec<C64> = x.iter().map(wide).collect();
        let a = p.dense();
        let y: Vec<C64> = (p.y.iter().enumerate())
            .map(|(k, y)| wide(y) * f64::from(p.mask[k % 256]))
            .collect();
        let ax = apply(&a, &x);
        let miss: Vec<C64> = ax.iter().zip(&y).map(|(a, y)| a - y).collect();
        let b = back(&a, &y);
        let mut g = back(&a, &miss);
        let peak = b.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let (lip, lam) = (at(Stat::Lipschitz), at(Stat::Lam));
        assert!((lam - 0.02 * peak).abs() <= 1e-5 * lam);
        let eps = (1e-2 * peak / lip).powi(2);
        for e in 0..256 {
            let (i, j) = (e / 16, e % 16);
            let (down, right) = ((i + 1) % 16 * 16 + j, i * 16 + (j + 1) % 16);
            let (dh, dw) = (x[down] - x[e], x[right] - x[e]);
            let w = 0.01 * peak / (dh.norm_sqr() + dw.norm_sqr() + eps).sqrt();
            g[down] += dh * w;
            g[right] += dw * w;
            g[e] -= (dh + dw) * w;
        }
        let z: Vec<C64> = x.iter().zip(&g).map(|(x, g)| x - g / lip).collect();
        let u = haar_soft(&z, lam / lip);
        let length = |v: &[C64]| v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt();
        let moved: Vec<C64> = x.iter().zip(&u).map(|(x, u)| x - u).collect();
        let truth = lip * length(&moved) / length(&b);
        let got = at(Stat::Residual);
        assert!(
            (got - truth).abs() <= 1e-3 * truth + 2e-6,
            "reported {got:e}, is {truth:e}"
        );
    }
}

/// Three levels of the orthonormal Haar transform of a 16 x 16 plane, its details soft-thresholded.
fn haar_soft(x: &[C64], t: f64) -> Vec<C64> {
    let mut v = x.to_vec();
    let h = std::f64::consts::FRAC_1_SQRT_2;
    let line = |v: &mut [C64], at: &dyn Fn(usize) -> usize, n: usize, inverse: bool| {
        let old: Vec<C64> = (0..n).map(|k| v[at(k)]).collect();
        for k in 0..n / 2 {
            if inverse {
                v[at(2 * k)] = (old[k] + old[n / 2 + k]) * h;
                v[at(2 * k + 1)] = (old[k] - old[n / 2 + k]) * h;
            } else {
                v[at(k)] = (old[2 * k] + old[2 * k + 1]) * h;
                v[at(n / 2 + k)] = (old[2 * k] - old[2 * k + 1]) * h;
            }
        }
    };
    for n in [16, 8, 4] {
        (0..n).for_each(|i| line(&mut v, &|k| i * 16 + k, n, false));
        (0..n).for_each(|j| line(&mut v, &|k| k * 16 + j, n, false));
    }
    for (e, z) in v.iter_mut().enumerate() {
        if e / 16 >= 2 || e % 16 >= 2 {
            *z *= (1.0 - t / z.norm()).max(0.0);
        }
    }
    for n in [4, 8, 16] {
        (0..n).for_each(|j| line(&mut v, &|k| k * 16 + j, n, true));
        (0..n).for_each(|i| line(&mut v, &|k| i * 16 + k, n, true));
    }
    v
}
