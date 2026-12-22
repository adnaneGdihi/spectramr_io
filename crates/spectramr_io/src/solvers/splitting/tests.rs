//! The lane's methods on problems whose answer is known without them.

use super::super::space::C32;
use super::super::space_cpu::{CpuSpace, CpuVector};
use super::super::tests::{Problem, draw, inner, least_squares, off};
use super::{Along, Ops, Stencil};
use super::super::space::Space;
use crate::core::meta::Meta;

fn num(v: f64) -> Meta {
    Meta::Float(v)
}

fn text(v: &str) -> Meta {
    Meta::Str(v.into())
}

/// `<D x, p> = <x, D^H p>` for both boundaries and both axes, on a block of a longer vector.
#[test]
fn a_difference_and_its_adjoint_are_adjoint() {
    let (plane, m) = ((5, 7), 70);
    let s = CpuSpace::new(2, 1);
    let (x, p) = (draw(1, 2 * m), draw(2, 4 * m));
    for along in [Along::Block, Along::H, Along::W] {
        for neumann in [false, true] {
            let op = |adjoint| Stencil {
                along,
                adjoint,
                neumann,
            };
            let mut dx = CpuVector::Own(vec![C32::default(); 2 * m]);
            let mut dp = CpuVector::Own(vec![C32::default(); 2 * m]);
            let from = (&CpuVector::In(&x), 0);
            s.stencil(plane, m, op(false), (1.0, false), from, (&mut dx, 0))
                .unwrap();
            // The second block of each item of p.
            let from = (&CpuVector::In(&p), 1);
            s.stencil(plane, m, op(true), (1.0, false), from, (&mut dp, 0))
                .unwrap();
            for i in 0..2 {
                let block = &p[(2 * i + 1) * m..(2 * i + 2) * m];
                let a = inner(&dx.get()[i * m..(i + 1) * m], block);
                let b = inner(&x[i * m..(i + 1) * m], &dp.get()[i * m..(i + 1) * m]);
                assert!((a - b).norm() < 1e-4, "{along:?} {neumann}: {a} {b}");
            }
        }
    }
}

/// Columns 0..`left` hold 0 and the rest 1: full single-coil data, unit map.
fn step_image((h, w): (usize, usize), left: usize) -> Problem {
    let mut p = Problem::new((1, 1, 1), (h, w));
    p.maps = vec![C32::new(1.0, 0.0); h * w];
    p.mask = vec![1.0; h * w];
    let image: Vec<C32> = (0..h * w)
        .map(|e| C32::new(f32::from(u8::from(e % w >= left)), 0.0))
        .collect();
    p.y = image;
    crate::kernels::fft::fft2c(&mut p.y, (h, w, 1), crate::kernels::fft::Dir::Forward, 1).unwrap();
    p
}

/// TV denoising of a step shrinks each plateau towards the other by `lam` per jump over its
/// width: two jumps a row when periodic, one with the Neumann boundary.
#[test]
fn tv_of_a_step_has_its_closed_form() {
    let ((h, w), left, lam) = ((6, 12), 4, 0.2);
    let p = step_image((h, w), left);
    for name in ["tv_sense_pdhg", "condat_vu_tv", "tv_sense_admm"] {
        for (boundary, jumps) in [("periodic", 2.0), ("neumann", 1.0)] {
            for tv in ["isotropic", "anisotropic"] {
                let opts = [
                    ("lam", num(lam)),
                    ("lambda_scale", text("absolute")),
                    ("tv", text(tv)),
                    ("boundary", text(boundary)),
                    ("max_iter", Meta::Int(3000)),
                    ("tol", num(1e-6)),
                ];
                let (x, _) = p.solve(name, &opts, 1).unwrap();
                let low = (jumps * lam / left as f64) as f32;
                let high = 1.0 - (jumps * lam / (w - left) as f64) as f32;
                for (e, v) in x.iter().enumerate() {
                    let want = if e % w < left { low } else { high };
                    let gap = (v - C32::new(want, 0.0)).norm();
                    assert!(gap < 2e-4, "{name} {boundary} {tv} at {e}: {v} for {want}");
                }
            }
        }
    }
}

/// Without a penalty the splitting methods reach the least-squares solution.
#[test]
fn no_penalty_is_least_squares() {
    let p = Problem::new((1, 4, 1), (6, 8));
    let want = least_squares(&p.dense(), &p.y, 0.0);
    for name in ["tv_sense_pdhg", "condat_vu_tv", "tv_sense_admm"] {
        let opts = [
            ("lam", num(0.0)),
            ("max_iter", Meta::Int(4000)),
            ("tol", num(1e-6)),
        ];
        let (x, _) = p.solve(name, &opts, 1).unwrap();
        assert!(off(&x, &want) < 1e-3, "{name}: {}", off(&x, &want));
    }
}
