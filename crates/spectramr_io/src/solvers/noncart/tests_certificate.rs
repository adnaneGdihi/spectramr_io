//! The certificate of `solvers/tests_certificate.rs` for the rows off the grid, against the exact
//! non-uniform DFT.

use super::super::check::{Shape, hard, solver};
use super::super::meta::{Convergence, Input};
use super::super::run_cpu::{Data, Slices, solve};
use super::super::space::{C32, Coils, Grid};
use super::super::tests::certificate::judge;
use super::super::tests::{C64, ONE, draw, wide};
use super::super::types::Given;
use super::tests::{dense, points};
use crate::core::meta::Meta;

const PLANE: (usize, usize) = (16, 16);
const M: usize = 180;
const COILS: usize = 3;
/// `converged` is about the NUFFT's system (J = 6, grid 2 N, and its Toeplitz embedding), which the
/// exact DFT's differs from by the window's truncation: the residuals agree to that and no further.
const NUFFT_FLOOR: f64 = 5e-5;

fn certify(name: &str, hostile: bool) {
    let what = format!("{name} (hostile: {hostile})");
    let m = solver(name).unwrap();
    let (h, w) = PLANE;
    let (traj, y) = (points(31, 1, M), draw(32, COILS * M));
    let maps: Vec<C32> = draw(33, COILS * h * w).iter().map(|z| z * 0.3).collect();
    // 20 ms of readout and a slow field, which the default segments carry to float32.
    let times: Vec<f32> = (0..M).map(|j| 0.02 * j as f32 / M as f32).collect();
    let field: Vec<f32> = (0..h * w).map(|e| 30.0 * (e as f32 / 40.0).sin()).collect();
    let off_resonance = name == "cg_sense_b0" || name == "conjugate_phase";
    let mut shape = Shape {
        coils: Coils {
            grid: Grid {
                items: 1,
                frames: 1,
                h,
                w,
            },
            sets: 1,
            coils: COILS,
            maps: ONE,
        },
        axes: vec![],
        mask: ONE,
        maps: true,
        inputs: vec![],
        arrays: vec![("trajectory".into(), vec![1, 2, M])],
    };
    let mut arrays = vec![Data::Real(&traj)];
    let mut given = Vec::new();
    let has = |k: &str| m.specs().any(|s| s.name == k);
    if off_resonance {
        shape.arrays.push(("field_map".into(), vec![1, h, w]));
        shape.arrays.push(("sample_times".into(), vec![M]));
        arrays.extend([Data::Real(&field), Data::Real(&times)]);
        given.push(("segments".to_string(), Meta::Int(12)));
    }
    if has("lam") {
        given.push(("lam".to_string(), Meta::Float(0.02)));
    }
    if name == "l1_wavelet_nufft" {
        given.push(("levels".to_string(), Meta::Int(3)));
    }
    let start: Vec<C32> = draw(34, h * w).iter().map(|z| z * 1e4).collect();
    let mut x_init = None;
    if hostile {
        for k in ["max_iter", "check_every"] {
            if has(k) {
                given.push((k.to_string(), Meta::Int(1)));
            }
        }
        if m.takes(Input::InitialImage) {
            shape.inputs.push(Input::InitialImage);
            x_init = Some(&start[..]);
        }
    }
    let q = hard(m, &shape, &given).unwrap();
    let ones = vec![1.0; M];
    let slices = Slices {
        y: Given::Kspace(&y),
        maps: Some(&maps),
        mask: &ones,
        x_init,
        x_ref: None,
        arrays,
    };
    let mut x = vec![C32::default(); h * w];
    let r = solve(name, &shape, &q, &slices, vec![&mut x], 1).unwrap();
    let mut a = dense(PLANE, &traj, &maps);
    if off_resonance {
        for (k, row) in a.iter_mut().enumerate() {
            let t = f64::from(times[k % M]);
            for (v, &f) in row.iter_mut().zip(&field) {
                *v *= C64::from_polar(1.0, std::f64::consts::TAU * f64::from(f) * t);
            }
        }
    }
    let y: Vec<C64> = y.iter().map(wide).collect();
    let tol = q.number("tol").unwrap_or(f64::NAN);
    if m.convergence == Convergence::Direct {
        assert!(["gridding", "conjugate_phase"].contains(&name), "{what}");
    }
    judge(m, &what, (&a, &y), (&x, &r), (tol, NUFFT_FLOOR), hostile);
}

#[test]
fn every_off_grid_residual_and_status_hold_outside_the_solver() {
    for name in [
        "cg_sense_nufft",
        "cg_sense_b0",
        "l1_image_nufft",
        "l1_wavelet_nufft",
        "gridding",
        "conjugate_phase",
    ] {
        certify(name, false);
        if !["gridding", "conjugate_phase"].contains(&name) {
            certify(name, true);
        }
    }
}
