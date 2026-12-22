//! The named methods on problems whose answer is known without them: a dense solve, a closed form,
//! the optimality conditions of the objective.

use super::super::methods::{STATS, Stat};
use super::super::space::{C32, status};
use super::{ONE, Problem, draw, least_squares, norm, off};
use crate::core::meta::Meta;
use crate::kernels::fft::{Dir, fft2c};
use crate::kernels::wavelet::Bank;

fn num(v: f64) -> Meta {
    Meta::Float(v)
}

fn at(r: &[f64], k: Stat, item: usize) -> f64 {
    r[k as usize * (r.len() / STATS.len()) + item]
}

#[test]
fn cg_sense_is_the_dense_tikhonov_solution() {
    for sets in [1, 2] {
        let p = Problem::new((1, 3, sets), (6, 8));
        let opts = [
            ("mu", num(0.05)),
            ("lambda_scale", Meta::Str("absolute".into())),
            ("max_iter", Meta::Int(200)),
        ];
        let (x, r) = p.solve("cg_sense", &opts, 1).unwrap();
        let want = least_squares(&p.dense(), &p.y, 0.05);
        assert!(off(&x, &want) < 2e-5, "{sets} sets: {}", off(&x, &want));
        assert_eq!(at(&r, Stat::Status, 0), status::CONVERGED);
        assert!(at(&r, Stat::Iterations, 0) < 200.0);
        // The objective from the dense matrix.
        let misfit: f64 = (p.dense().iter().zip(&p.y).enumerate())
            .filter(|(k, _)| p.mask[k % 48] != 0.0)
            .map(|(_, (row, y))| {
                let ax: super::C64 = row.iter().zip(&x).map(|(a, x)| a * super::wide(x)).sum();
                (ax - super::wide(y)).norm_sqr()
            })
            .sum();
        let want = 0.5 * misfit + 0.025 * norm(&x).powi(2);
        assert!((at(&r, Stat::Objective, 0) - want).abs() < 1e-5 * want);
    }
}

#[test]
fn a_strong_pull_to_the_reference_returns_it_and_a_solution_is_a_fixed_start() {
    let p = Problem::new((1, 3, 1), (8, 8));
    let (reference, shape) = (draw(6, 64), p.shape());
    let row = super::solver("cg_sense").unwrap();
    let mut given = p.slices();
    given.x_ref = Some(&reference);
    let opts = [("mu".to_string(), num(1e6))];
    let q = super::hard(row, &shape, &opts).unwrap();
    let mut x = vec![C32::default(); 64];
    super::solve("cg_sense", &shape, &q, &given, vec![&mut x], 1).unwrap();
    assert!(off(&x, &reference) < 1e-5);
    // Started at its solution, CG has nothing left to do.
    let opts = [
        ("mu".to_string(), num(0.1)),
        ("max_iter".to_string(), Meta::Int(100)),
    ];
    let q = super::hard(row, &shape, &opts).unwrap();
    let mut given = p.slices();
    super::solve("cg_sense", &shape, &q, &given, vec![&mut x], 1).unwrap();
    let start = x.clone();
    given.x_init = Some(&start);
    let opts = [("mu".to_string(), num(0.1)), ("tol".to_string(), num(1e-4))];
    let q = super::hard(row, &shape, &opts).unwrap();
    let r = super::solve("cg_sense", &shape, &q, &given, vec![&mut x], 1).unwrap();
    assert_eq!(at(&r, Stat::Iterations, 0), 0.0);
    assert_eq!(x, start);
}

/// Fully sampled, one coil, unit map: `x = Psi^H S_lam(Psi F^H y)`.
#[test]
fn l1_wavelet_is_its_closed_form_on_full_data() {
    let (h, w) = (32, 48);
    let mut p = Problem::new((1, 1, 1), (h, w));
    p.maps = vec![C32::new(1.0, 0.0); h * w];
    p.mask = vec![1.0; h * w];
    let opts = [
        ("lam", num(0.6)),
        ("lambda_scale", Meta::Str("absolute".into())),
        ("levels", Meta::Int(2)),
    ];
    let (x, r) = p.solve("l1_wavelet", &opts, 1).unwrap();
    let (mut want, mut tmp) = (p.y.clone(), vec![C32::default(); h * w]);
    fft2c(&mut want, (h, w, 1), Dir::Inverse, 1).unwrap();
    let bank = Bank::new("db4", 2).unwrap();
    bank.plane(&mut want, (h, w), false, &mut tmp, 1);
    for (e, z) in want.iter_mut().enumerate() {
        if e / w >= h / 4 || e % w >= w / 4 {
            *z *= (1.0 - 0.6 / z.norm()).max(0.0);
        }
    }
    bank.plane(&mut want, (h, w), true, &mut tmp, 1);
    assert!(off(&x, &want) < 2e-6, "{}", off(&x, &want));
    assert_eq!(at(&r, Stat::Status, 0), status::CONVERGED);
}

/// `A^H (A x - y) = -lam x / |x|` where `x != 0`, and at most `lam` in size elsewhere.
#[test]
fn l1_image_meets_its_optimality_conditions() {
    let p = Problem::new((1, 4, 1), (8, 12));
    let a = p.dense();
    for restart in [false, true] {
        let opts = [
            ("lam", num(0.4)),
            ("max_iter", Meta::Int(4000)),
            ("tol", num(1e-6)),
            (
                "restart",
                Meta::Str(if restart { "gradient" } else { "none" }.into()),
            ),
        ];
        let (x, r) = p.solve("l1_image", &opts, 1).unwrap();
        let lam = at(&r, Stat::Lam, 0);
        let res: Vec<super::C64> = (a.iter().zip(&p.y).enumerate())
            .map(|(k, (row, y))| {
                let ax: super::C64 = row.iter().zip(&x).map(|(a, x)| a * super::wide(x)).sum();
                (ax - super::wide(y)) * f64::from(p.mask[k % 96])
            })
            .collect();
        let mut zeros = 0;
        for (j, x) in x.iter().enumerate() {
            let g: super::C64 = a.iter().zip(&res).map(|(row, r)| row[j].conj() * r).sum();
            let x = super::wide(x);
            if x.norm() == 0.0 {
                zeros += 1;
                assert!(g.norm() <= lam * (1.0 + 1e-3), "{} over {lam}", g.norm());
            } else {
                assert!((g + x / x.norm() * lam).norm() < 2e-2 * lam, "pixel {j}");
            }
        }
        assert!(
            (1..96).contains(&zeros),
            "{zeros} zeros: the test needs both kinds"
        );
    }
}

#[test]
fn momentum_and_restart_reach_the_same_minimum() {
    let p = Problem::new((2, 4, 1), (16, 16));
    let run = |momentum, restart, n| {
        let opts = [
            ("lam", num(0.005)),
            ("levels", Meta::Int(1)),
            (
                "momentum",
                Meta::Str(if momentum { "nesterov" } else { "none" }.into()),
            ),
            (
                "restart",
                Meta::Str(if restart { "gradient" } else { "none" }.into()),
            ),
            ("max_iter", Meta::Int(n)),
            ("tol", num(0.0)),
        ];
        p.solve("l1_wavelet", &opts, 1).unwrap()
    };
    let (best, _) = run(true, true, 3000);
    for (m, r, n, bound) in [(false, false, 6000, 2e-3), (true, false, 3000, 1e-3)] {
        let (x, _) = run(m, r, n);
        assert!(off(&x, &best) < bound, "momentum {m}: {}", off(&x, &best));
    }
}

#[test]
fn an_item_has_the_same_bits_alone_in_a_batch_and_at_any_thread_count() {
    let mut p = Problem::new((3, 4, 1), (32, 24));
    // Items of different scale converge at different iterations.
    let n = p.c.data();
    p.y[n..2 * n].iter_mut().for_each(|z| *z *= 1e4);
    p.maps[2 * n..]
        .iter_mut()
        .enumerate()
        .for_each(|(e, z)| *z *= 1.0 + (e % 7) as f32);
    let cg = [
        ("mu", num(0.2)),
        ("tol", num(1e-4)),
        ("check_every", Meta::Int(1)),
    ];
    let l1 = [
        ("lam", num(0.1)),
        ("levels", Meta::Int(1)),
        ("tol", num(1e-3)),
        ("max_iter", Meta::Int(400)),
        ("restart", Meta::Str("gradient".into())),
    ];
    for (name, opts) in [
        ("cg_sense", &cg[..]),
        ("l1_wavelet", &l1[..]),
        ("zero_filled", &[]),
    ] {
        let (x, r) = p.solve(name, opts, 1).unwrap();
        let (y, q) = p.solve(name, opts, 6).unwrap();
        assert_eq!(x, y, "{name}: threads");
        assert_eq!(bits(&r), bits(&q), "{name}: record of threads");
        let mut late = opts.to_vec();
        if name != "zero_filled" {
            late.push(("early_exit", Meta::Bool(false)));
        }
        let (y, q) = p.solve(name, &late, 1).unwrap();
        assert_eq!(x, y, "{name}: early exit");
        assert_eq!(bits(&r), bits(&q), "{name}: record of early exit");
        for i in 0..3 {
            let (alone, s) = p.item(i).solve(name, opts, 1).unwrap();
            let m = p.c.image();
            assert_eq!(x[i * m..(i + 1) * m], alone[..], "{name}: item {i}");
            let mine: Vec<f64> = (0..STATS.len()).map(|k| r[3 * k + i]).collect();
            assert_eq!(bits(&mine), bits(&s), "{name}: record of item {i}");
        }
        if name != "zero_filled" {
            let its: Vec<f64> = (0..3).map(|i| at(&r, Stat::Iterations, i)).collect();
            assert!(
                its.iter().any(|v| *v != its[0]),
                "{name}: {its:?} all stop together"
            );
        }
    }
}

fn bits(v: &[f64]) -> Vec<u64> {
    v.iter().map(|v| v.to_bits()).collect()
}

/// A relative weight scales with the data: `c y` gives `c x`.
#[test]
fn a_relative_weight_makes_the_solve_equivariant() {
    let p = Problem::new((1, 3, 1), (16, 16));
    let mut q = p.clone();
    q.y.iter_mut().for_each(|z| *z *= 1024.0);
    for name in ["cg_sense", "l1_wavelet", "l1_image"] {
        let weight = if name == "cg_sense" { "mu" } else { "lam" };
        let mut opts = vec![(weight, num(0.05))];
        if name == "l1_wavelet" {
            opts.push(("levels", Meta::Int(1)));
        }
        let (x, _) = p.solve(name, &opts, 1).unwrap();
        let (y, _) = q.solve(name, &opts, 1).unwrap();
        let x: Vec<C32> = x.iter().map(|z| z * 1024.0).collect();
        assert_eq!(x, y, "{name}");
    }
}

#[test]
fn zero_data_gives_a_zero_image_and_a_finite_record() {
    let mut p = Problem::new((1, 2, 1), (16, 16));
    p.y.fill(C32::default());
    p.lead = ONE;
    for (name, opts) in [
        ("cg_sense", vec![]),
        (
            "l1_wavelet",
            vec![("levels", Meta::Int(1)), ("lam", num(0.1))],
        ),
    ] {
        let (x, r) = p.solve(name, &opts, 1).unwrap();
        assert!(x.iter().all(|z| *z == C32::default()), "{name}");
        assert_eq!(at(&r, Stat::Status, 0), status::CONVERGED, "{name}");
        assert_eq!(at(&r, Stat::Residual, 0), 0.0, "{name}");
    }
}
