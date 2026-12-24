//! The certificates of the splitting rows the shared one does not fit. A primal-dual or split
//! method reports a residual of variables it does not return, so `converged` is held against the
//! image: at `lam = 0` it solves the least squares problem, at `lam > 0` it is near the objective
//! of a long run, both computed here in float64. `prox_newton_l1_wavelet_tv` is held to its own
//! gradient mapping in `krylov/tests.rs`.

use super::super::check::{Shape, hard, solver};
use super::super::meta::Input;
use super::super::methods::{STATS, Stat};
use super::super::run_cpu::solve;
use super::super::space::{C32, status};
use super::certificate::{apply, back, length};
use super::{C64, Problem, draw, wide};
use crate::core::meta::Meta;

/// The rows certified here.
pub const OWN: &[&str] = &[
    "tv_sense_pdhg",
    "tv_sense_admm",
    "split_bregman_tv",
    "condat_vu_tv",
    "tgv_sense_pdhg",
    "joint_l1_wavelet",
    "pcg_sense",
    "homodyne",
    "pocs_pf",
    "spdhg_tv_sense",
    "prox_newton_l1_wavelet_tv",
    "uwt_sense_pdhg",
    "uwt_sense_admm",
    "shearlet_sense_pdhg",
    "shearlet_sense_admm",
    // Non-convex: it never reports `converged`; its steps are held in `tests/test_solvers_sparsity.py`.
    "dlmri",
];

const FRAMES: [&str; 4] = [
    "uwt_sense_pdhg",
    "uwt_sense_admm",
    "shearlet_sense_pdhg",
    "shearlet_sense_admm",
];

const TV: [&str; 5] = [
    "tv_sense_pdhg",
    "tv_sense_admm",
    "split_bregman_tv",
    "condat_vu_tv",
    "spdhg_tv_sense",
];
const SIDE: usize = 16;
const N: usize = SIDE * SIDE;
const TOL: f64 = 1e-3;

struct Run {
    x: Vec<C64>,
    status: f64,
    residual: f64,
    lam: f64,
}

/// `name` on `p`, from a start `1e4` times the data's size when `far`.
fn run(name: &str, p: &Problem, given: &[(&str, Meta)], far: bool, maps: bool) -> Run {
    let m = solver(name).unwrap();
    let mut given: Vec<(String, Meta)> = (given.iter())
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    if m.draws {
        given.push(("seed".into(), Meta::Int(3)));
    }
    let start: Vec<C32> = draw(77, N).iter().map(|z| z * 1e4).collect();
    let mut shape: Shape = p.shape();
    let mut a = p.slices();
    shape.axes = vec![1; m.coupled.len()];
    if !maps {
        (shape.maps, a.maps) = (false, None);
    }
    if far && m.takes(Input::InitialImage) {
        shape.inputs.push(Input::InitialImage);
        a.x_init = Some(&start);
    }
    let q = hard(m, &shape, &given).unwrap();
    let mut x = vec![C32::default(); N];
    let r = solve(name, &shape, &q, &a, vec![&mut x], 1).unwrap();
    let at = |k: Stat| r[k as usize * r.len() / STATS.len()];
    Run {
        x: x.iter().map(wide).collect(),
        status: at(Stat::Status),
        residual: at(Stat::Residual),
        lam: at(Stat::Lam),
    }
}

fn masked(p: &Problem) -> Vec<C64> {
    (p.y.iter().enumerate())
        .map(|(k, y)| wide(y) * f64::from(p.mask[k % p.mask.len()]))
        .collect()
}

/// `||A^H (y - A x) - mu x|| / ||A^H y||` and `0.5 ||A x - y||^2`.
fn fit(p: &Problem, x: &[C64], mu: f64) -> (f64, f64) {
    let (dense, y) = (p.dense(), masked(p));
    let r: Vec<C64> = apply(&dense, x)
        .iter()
        .zip(&y)
        .map(|(a, y)| y - a)
        .collect();
    let left: Vec<C64> = back(&dense, &r)
        .iter()
        .zip(x)
        .map(|(g, x)| g - x * mu)
        .collect();
    let b = back(&dense, &y);
    (length(&left) / length(&b), 0.5 * length(&r).powi(2))
}

fn total_variation(x: &[C64]) -> f64 {
    (0..N)
        .map(|e| {
            let (i, j) = (e / SIDE, e % SIDE);
            let down = x[(i + 1) % SIDE * SIDE + j] - x[e];
            let right = x[i * SIDE + (j + 1) % SIDE] - x[e];
            (down.norm_sqr() + right.norm_sqr()).sqrt()
        })
        .sum()
}

fn options(lam: Option<f64>, max_iter: i64) -> Vec<(&'static str, Meta)> {
    let mut o = vec![
        ("tol", Meta::Float(TOL)),
        ("max_iter", Meta::Int(max_iter)),
        ("check_every", Meta::Int(1)),
    ];
    match lam {
        Some(v) => o.push(("lam", Meta::Float(v))),
        None => o.push(("mu", Meta::Float(0.01))),
    }
    o
}

#[test]
fn converged_splitting_rows_solve_the_least_squares_problem() {
    let p = Problem::new((1, 3, 1), (SIDE, SIDE));
    let penalised = (TV.iter().chain(&FRAMES)).chain(&["tgv_sense_pdhg", "joint_l1_wavelet"]);
    let rows = penalised
        .map(|&n| (n, Some(0.0), 2.0))
        .chain([("pcg_sense", None, 10.0)]);
    for (name, lam, slack) in rows {
        let good = run(name, &p, &options(lam, 5000), false, true);
        let mu = if lam.is_none() { good.lam } else { 0.0 };
        let (truth, _) = fit(&p, &good.x, mu);
        println!(
            "{name}: status {}, reported {:.2e}, outside {truth:.2e}",
            good.status, good.residual
        );
        assert_eq!(good.status, status::CONVERGED, "{name}");
        assert!(truth <= slack * TOL, "{name}: converged at {truth:e}");

        let bad = run(name, &p, &options(lam, 1), true, true);
        assert_eq!(bad.status, status::MAX_ITER, "{name}: one iteration");
    }
}

#[test]
fn converged_tv_rows_are_at_the_objective_of_a_long_run() {
    let p = Problem::new((1, 3, 1), (SIDE, SIDE));
    for name in TV {
        let good = run(name, &p, &options(Some(0.01), 5000), false, true);
        let mut long = options(Some(0.01), 5000);
        long[0].1 = Meta::Float(0.0);
        let best = run(name, &p, &long, false, true);
        let j = |r: &Run| fit(&p, &r.x, 0.0).1 + r.lam * total_variation(&r.x);
        let (got, reference) = (j(&good), j(&best));
        println!(
            "{name}: status {}, J {got:.6e}, long run {reference:.6e}",
            good.status
        );
        assert_eq!(good.status, status::CONVERGED, "{name}");
        assert!(got <= reference * (1.0 + 10.0 * TOL), "{name}");
    }
}

/// One coil of unit sensitivity whose mask leaves out the first six columns.
fn partial() -> Problem {
    let mut p = Problem::new((1, 1, 1), (SIDE, SIDE));
    p.maps.fill(C32::new(1.0, 0.0));
    p.mask = (0..N).map(|e| f32::from(u8::from(e % SIDE >= 6))).collect();
    p
}

#[test]
fn pocs_converged_is_a_fixed_point_of_its_cycle() {
    let p = partial();
    let y = masked(&p);
    let mut full = p.clone();
    full.mask.fill(1.0);
    let f = full.dense();
    // The sampled run is 2 lines below the centre column 8 and 7 above: a Hann half-width of 2.
    let low: Vec<C64> = (y.iter().enumerate())
        .map(|(e, y)| {
            let k = (e % SIDE) as f64 - 8.0;
            let w = 0.5 + 0.5 * (std::f64::consts::PI * k / 3.0).cos();
            y * if k.abs() <= 2.0 { w } else { 0.0 }
        })
        .collect();
    let low = back(&f, &low);
    let floor = low.iter().map(|z| z.norm()).fold(0.0, f64::max) / 16384.0;
    let cycle = |x: &[C64]| {
        let z: Vec<C64> = (x.iter().zip(&low))
            .map(|(x, l)| l / l.norm().max(floor) * x.norm())
            .collect();
        let k: Vec<C64> = (apply(&f, &z).iter().zip(&y).zip(&p.mask))
            .map(|((z, y), m)| if *m == 0.0 { *z } else { *y })
            .collect();
        back(&f, &k)
    };
    let given = [
        ("pe_axis", Meta::Str("w".into())),
        ("tol", Meta::Float(TOL)),
        ("max_iter", Meta::Int(500)),
        ("check_every", Meta::Int(1)),
    ];
    let r = run("pocs_pf", &p, &given, false, false);
    let next = cycle(&r.x);
    let moved: Vec<C64> = next.iter().zip(&r.x).map(|(a, b)| a - b).collect();
    let truth = length(&moved) / length(&next);
    println!(
        "pocs_pf: status {}, reported {:.2e}, outside {truth:.2e}",
        r.status, r.residual
    );
    assert_eq!(r.status, status::CONVERGED);
    assert!(truth <= 1.3 * TOL, "{truth:e}");
}

#[test]
fn partial_fourier_rows_screen_their_data() {
    let given = [("pe_axis", Meta::Str("w".into()))];
    for name in ["homodyne", "pocs_pf"] {
        let mut p = partial();
        p.y.fill(C32::default());
        let r = run(name, &p, &given, false, false);
        assert_eq!(r.status, status::NO_SIGNAL, "{name}");
        assert!(r.x.iter().all(|z| z.norm() == 0.0), "{name}");
    }
}
