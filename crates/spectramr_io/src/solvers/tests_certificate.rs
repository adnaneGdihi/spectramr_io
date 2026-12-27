//! Every method's reported residual and status against values computed outside the solver in
//! float64, at its defaults and at a hostile setting. A new method is covered by its
//! registration; one that no certificate here fits fails until it brings its own.
//!
//! Linear systems: the reported residual IS `||b - (A^H A + mu) x|| / ||b||`. Proximal methods
//! report the gradient mapping at the point the last prox was taken of; the prox gradient step is
//! nonexpansive, so the mapping at `x`, computed here, is no larger. Reweighted least squares
//! reports the residual of the weighted system whose weights are those of `x` itself.

use super::super::check::hard;
use super::super::meta::{Convergence, Domain, Input, SolverMeta, Task, Trajectory};
use super::super::methods::{STATS, Stat, solvers};
use super::super::run_cpu::solve;
use super::super::space::{C32, status};
use super::{C64, Problem, draw, wide};
use crate::core::meta::Meta;
use crate::kernels::wavelet::Bank;

const PLANE: (usize, usize) = (16, 16);
pub(in crate::solvers) fn apply(a: &[Vec<C64>], x: &[C64]) -> Vec<C64> {
    let row = |r: &Vec<C64>| r.iter().zip(x).map(|(a, x)| a * x).sum();
    a.iter().map(row).collect()
}

pub(in crate::solvers) fn back(a: &[Vec<C64>], y: &[C64]) -> Vec<C64> {
    (0..a[0].len())
        .map(|e| a.iter().zip(y).map(|(r, y)| r[e].conj() * y).sum())
        .collect()
}

pub(super) fn length(v: &[C64]) -> f64 {
    v.iter().map(|z| z.norm_sqr()).sum::<f64>().sqrt()
}

/// `f` on the wavelet details of `x`, at the methods' default wavelet.
fn on_details(x: &[C64], f: impl Fn(C64) -> C64) -> Vec<C64> {
    let bank = Bank::new("db4", 3).unwrap();
    let free = bank.coarse(PLANE.0, PLANE.1).unwrap();
    let mut v: Vec<C32> = (x.iter())
        .map(|z| C32::new(z.re as f32, z.im as f32))
        .collect();
    let mut tmp = v.clone();
    bank.plane(&mut v, PLANE, false, &mut tmp, 1);
    for (e, z) in v.iter_mut().enumerate() {
        if e / PLANE.1 >= free.0 || e % PLANE.1 >= free.1 {
            let s = f(wide(z));
            *z = C32::new(s.re as f32, s.im as f32);
        }
    }
    bank.plane(&mut v, PLANE, true, &mut tmp, 1);
    v.iter().map(wide).collect()
}

/// The prox of the row's regulariser at the weight `t`, in the basis it names.
fn prox(m: &SolverMeta, x: &[C64], t: f64) -> Vec<C64> {
    let soft = |z: C64| z * (1.0 - t / z.norm()).max(0.0);
    let hard = |z: C64| if z.norm() > t { z } else { C64::default() };
    match (m.regularisers[0].g, m.regularisers[0].transform) {
        ("l1", "identity") => x.iter().map(|&z| soft(z)).collect(),
        ("l1_of_details", "orthonormal_wavelet") => on_details(x, soft),
        ("l0_of_details", "orthonormal_wavelet") => on_details(x, hard),
        // `constrained_sense` at its default, the real images.
        ("indicator", "identity") => x.iter().map(|z| C64::new(z.re, 0.0)).collect(),
        other => panic!("{}: no certificate for the regulariser {other:?}", m.name),
    }
}

fn certify(m: &SolverMeta, p: &Problem, hostile: bool) {
    let what = format!("{} (hostile: {hostile})", m.name);
    assert_eq!(
        m.operator, "sense_cartesian",
        "{what}: no dense operator here"
    );
    let has = |k: &str| m.specs().any(|s| s.name == k);
    let mut given = Vec::new();
    if has("lam") {
        given.push(("lam".to_string(), Meta::Float(0.02)));
    }
    if has("seed") && m.draws {
        given.push(("seed".to_string(), Meta::Int(0)));
    }
    let mut shape = p.shape();
    let mut a = p.slices();
    let start: Vec<C32> = draw(77, 256).iter().map(|z| z * 1e4).collect();
    if hostile {
        for k in ["max_iter", "check_every"] {
            if has(k) {
                given.push((k.to_string(), Meta::Int(1)));
            }
        }
        if m.takes(Input::InitialImage) {
            shape.inputs.push(Input::InitialImage);
            a.x_init = Some(&start);
        }
    }
    let q = hard(m, &shape, &given).unwrap();
    let mut x = vec![C32::default(); 256];
    let r = solve(m.name, &shape, &q, &a, vec![&mut x], 1).unwrap();
    let y: Vec<C64> = (p.y.iter().enumerate())
        .map(|(k, y)| wide(y) * f64::from(p.mask[k % p.mask.len()]))
        .collect();
    let tol = q.number("tol").unwrap_or(f64::NAN);
    judge(m, &what, (&p.dense(), &y), (&x, &r), (tol, 0.0), hostile);
}

/// The record `r` of the image `x` against the dense system `(A, y)`. `floor` is how far the
/// method's operator may be from `A`, as a relative residual.
pub fn judge(
    m: &SolverMeta,
    what: &str,
    (dense, y): (&[Vec<C64>], &[C64]),
    (x, r): (&[C32], &[f64]),
    (tol, floor): (f64, f64),
    hostile: bool,
) {
    let at = |k: Stat| r[k as usize * r.len() / STATS.len()];
    let (got, residual) = (at(Stat::Status), at(Stat::Residual));
    if m.convergence == Convergence::Direct {
        assert!(
            residual.is_nan(),
            "{what}: a direct method has no residual to certify"
        );
        return;
    }
    let x: Vec<C64> = x.iter().map(wide).collect();
    let b = back(dense, y);
    let ax = apply(dense, &x);
    let gradient = back(
        dense,
        &ax.iter().zip(y).map(|(a, y)| a - y).collect::<Vec<_>>(),
    );
    let quadratic = m.regularisers.iter().all(|r| r.quadratic);
    let truth = if quadratic {
        assert!(
            m.regularisers.iter().all(|r| r.transform == "identity"),
            "{what}: no certificate for this quadratic"
        );
        let mu = at(Stat::Lam);
        let left: Vec<C64> = gradient.iter().zip(&x).map(|(g, x)| g + x * mu).collect();
        length(&left) / length(&b)
    } else if m.algorithm.name == "irls" {
        let peak = b.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let lam = at(Stat::Lam);
        assert!((lam / (0.02 * peak) - 1.0).abs() < 1e-5, "{what}: {lam}");
        // At p = 1/2, W = |x|^(1/2) and q = x / W; the scale of the weights cancels in the ratio.
        let root = |z: &C64| z.norm().sqrt();
        let left: Vec<C64> = (gradient.iter().zip(&x))
            .filter(|(_, x)| x.norm() > 0.0)
            .map(|(g, x)| g * root(x) + x * (lam / root(x)))
            .collect();
        let right: Vec<C64> = b.iter().zip(&x).map(|(b, x)| b * root(x)).collect();
        length(&left) / length(&right)
    } else if ["nlcg", "lbfgs"].contains(&m.algorithm.name) {
        let peak = b.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let (lam, eps) = (at(Stat::Lam), (1e-3 * peak / at(Stat::Lipschitz)).powi(2));
        // x - Psi^H (c - c / sqrt(|c|^2 + eps)) = Psi^H (c / sqrt(|c|^2 + eps)), 0 on the free band.
        let kept = on_details(&x, |c| c - c / (c.norm_sqr() + eps).sqrt());
        let left: Vec<C64> = (gradient.iter().zip(x.iter().zip(&kept)))
            .map(|(g, (x, k))| g + (x - k) * lam)
            .collect();
        length(&left) / length(&b)
    } else {
        assert_eq!(
            m.regularisers.len(),
            1,
            "{what}: no certificate for a sum of penalties"
        );
        let (lam, step) = (at(Stat::Lam), at(Stat::Step));
        let peak = b.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let weighted = m.specs().any(|s| s.name == "lam");
        assert!(
            !weighted || (lam / (0.02 * peak) - 1.0).abs() < 1e-5,
            "{what}: {lam}"
        );
        let z: Vec<C64> = x.iter().zip(&gradient).map(|(x, g)| x - g * step).collect();
        let u = prox(m, &z, step * lam);
        let moved: Vec<C64> = x.iter().zip(&u).map(|(x, u)| x - u).collect();
        length(&moved) / step / length(&b)
    };
    println!("{what}: status {got}, reported {residual:.3e}, outside {truth:.3e}");
    if quadratic || ["irls", "nlcg", "lbfgs"].contains(&m.algorithm.name) {
        assert!(
            (residual - truth).abs() <= 1e-3 * truth + 4e-7 + floor,
            "{what}: reported {residual:e}, is {truth:e}"
        );
    } else {
        assert!(
            truth <= residual * 1.001 + 1e-6 + floor,
            "{what}: reported {residual:e}, is {truth:e}"
        );
    }
    if got == status::CONVERGED {
        assert!(
            truth <= 1.3 * tol + floor,
            "{what}: converged at {truth:e} over {tol:e}"
        );
    } else {
        assert_eq!(got, status::MAX_ITER, "{what}");
        assert!(residual > tol, "{what}: {residual:e} passes {tol:e}");
    }
    if hostile {
        assert_eq!(got, status::MAX_ITER, "{what}: one iteration from there");
        assert!(truth > tol, "{what}: the hostile setting is not hostile");
    }
}

/// They need an array this problem does not have: `sms_sense` is held to the same rules in
/// kspace/tests_sms_sense.rs, `muse` to a float64 reference in tests/test_solvers_phase2.py.
const WITH_ARRAYS: &[&str] = &["muse", "sms_sense"];

/// The methods that read maps and make an image from Cartesian k-space.
pub(super) fn sense_image(m: &SolverMeta) -> bool {
    let grid = m.trajectory == Trajectory::Cartesian;
    let image = m.output_domain == Domain::Image;
    let given = !WITH_ARRAYS.contains(&m.name);
    let image = image && m.task == Task::Reconstruction; // not a map such as a g-factor
    m.input_domain == Domain::Kspace && m.takes(Input::Maps) && grid && image && given
}

#[test]
fn every_reported_residual_and_status_hold_outside_the_solver() {
    let p = Problem::new((1, 3, 1), PLANE);
    // Held elsewhere: a direct row, or one that reads no maps or makes no image, has no SENSE residual (the voxelwise fits in
    // `fit/`, GRAPPA and SPIRiT in `kspace/`, NLINV in `nonlinear/`), the rows off the grid are
    // judged in `noncart/`, a coupled row needs frames (the low-rank rows in
    // `tests/test_solvers_lowrank*.py`), and the splitting rows list theirs.
    let own = super::certificate_splitting::OWN;
    let certified = |m: &&SolverMeta| {
        let iterates = m.convergence != Convergence::Direct;
        sense_image(m) && m.coupled.is_empty() && iterates && !own.contains(&m.name)
    };
    for m in solvers().filter(certified) {
        certify(m, &p, false);
        certify(m, &p, true);
    }
}
