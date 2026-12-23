//! PDHG off the grid iterates with the Toeplitz normal operator and tests its residual with the
//! NUFFT forward: the two differ by the window's error, and the residual still falls.

use super::super::algo::stop::Rule;
use super::super::ops::Operator;
use super::super::space::Space;
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::super::splitting::pdhg::{Constraint, Options, Pdhg};
use super::super::tests::{ONE, draw, norm};
use super::sense_nufft::{Off, SenseNufft};
use super::tests::{H, W, coils, points};

#[test]
fn the_pdhg_residual_off_the_grid_reaches_a_tight_tolerance() {
    let (m, c) = (400, coils(1, 2));
    let (traj, root) = (points(41, 1, m), vec![1.0; m]);
    let (maps, y) = (draw(42, 2 * H * W), draw(43, 2 * m));
    let traj = CpuWeights::In(&traj);
    let off_grid = Off::<CpuSpace> {
        traj: &traj,
        items: 1,
        frames: 1,
        m,
    };
    let s = CpuSpace::new(1, 1);
    let weights = (CpuWeights::In(&root), ONE);
    let mut a =
        SenseNufft::new(&s, c, Some(CpuVector::In(&maps)), &off_grid, weights, true).unwrap();
    let n = a.image_len();
    // ||A||^2 from below by the power method, with room.
    let (mut v, mut w) = (CpuVector::Own(draw(44, n)), s.vector(n).unwrap());
    let mut top = 0.0;
    for _ in 0..40 {
        a.normal(&s, &v, &mut w).unwrap();
        top = norm(w.get()) / norm(v.get());
        let scale = 1.0 / norm(w.get()) as f32;
        v = CpuVector::Own(w.get().iter().map(|z| z * scale).collect());
    }
    let top = 1.1 * top;
    let mut b = s.vector(n).unwrap();
    a.rhs(&s, &CpuVector::In(&y), &mut b).unwrap();
    let tol = 1e-5;
    let o = Options {
        rule: Rule {
            max_iter: 2000,
            tol,
            check_every: 10,
            early_exit: true,
        },
        sigma: 1.0 / top.sqrt(),
        gradient: false,
        constraint: Constraint::None,
    };
    let (bound, x0) = (s.scalars(top).unwrap(), s.vector(n).unwrap());
    let my = CpuVector::Own(y.clone());
    let mut p = Pdhg::start(&s, o, &mut a, &mut [], &bound, &b, my, &x0).unwrap();
    p.advance(&s, 2000, &mut a, &mut []).unwrap();
    let left = (p.gate.size2.get()[0] / p.gate.reference2.get()[0]).sqrt();
    assert!(left <= tol, "{left:e} after {}", p.gate.count.get()[0]);
}
