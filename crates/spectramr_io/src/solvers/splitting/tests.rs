//! The lane's methods on problems whose answer is known without them.

use super::super::algo::stop::Rule;
use super::super::reg::Prox;
use super::super::space::{C32, Space, num as constant, status};
use super::super::space_cpu::{CpuScalars, CpuSpace, CpuVector};
use super::super::tests::{Problem, draw, inner, least_squares, off};
use super::pocs::Pocs;
use super::{Along, Ops, Set, Stencil};
use crate::core::error::Result;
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

/// With `alpha0` large `v` is held constant, 0 for a periodic step: TGV is TV.
#[test]
fn tgv_with_a_heavy_second_order_is_tv_on_a_step() {
    let ((h, w), left, lam) = ((6, 12), 4, 0.2);
    let p = step_image((h, w), left);
    let opts = [
        ("lam", num(lam)),
        ("lambda_scale", text("absolute")),
        ("alpha_ratio", num(100.0)),
        ("max_iter", Meta::Int(6000)),
        ("tol", num(1e-6)),
    ];
    let (x, _) = p.solve("tgv_sense_pdhg", &opts, 1).unwrap();
    let low = (2.0 * lam / left as f64) as f32;
    let high = 1.0 - (2.0 * lam / (w - left) as f64) as f32;
    for (e, v) in x.iter().enumerate() {
        let want = if e % w < left { low } else { high };
        let gap = (v - C32::new(want, 0.0)).norm();
        assert!(gap < 1e-3, "at {e}: {v} for {want}");
    }
}

/// `<K x, u> = <x, K^H u>` for both TGV terms.
#[test]
fn the_tgv_terms_are_adjoint() {
    use super::super::reg::Split;
    use super::super::space::Space;
    use super::tgv::{First, Second};
    let (plane, n) = ((5, 7), 35);
    let (x, all) = (draw(3, 2 * 3 * n), draw(4, 2 * 3 * n));
    let s = CpuSpace::new(2, 1);
    let lam = || s.scalars(1.0).unwrap();
    let mut first = First {
        lam: lam(),
        plane,
        n,
    };
    let mut second = Second {
        lam: lam(),
        plane,
        n,
    };
    let terms: [&mut dyn Split<CpuSpace>; 2] = [&mut first, &mut second];
    for t in terms {
        let m = t.dual_len();
        let u = &all[..2 * m];
        let mut kx = CpuVector::Own(vec![C32::default(); 2 * m]);
        let mut ku = CpuVector::Own(vec![C32::default(); 6 * n]);
        t.analyse(&s, &CpuVector::In(&x), &mut kx).unwrap();
        t.synthesise(&s, &CpuVector::In(u), &mut ku).unwrap();
        let (a, b) = (inner(kx.get(), u), inner(&x, ku.get()));
        assert!((a - b).norm() < 1e-4, "{a} {b}");
    }
}

/// LSQR, preconditioned CG and CG solve one system.
#[test]
fn lsqr_and_pcg_reach_the_tikhonov_solution() {
    for items in [1, 2] {
        let p = Problem::new((items, 3, 1), (6, 8));
        let opts = [
            ("mu", num(0.05)),
            ("lambda_scale", text("absolute")),
            ("max_iter", Meta::Int(300)),
        ];
        for name in ["lsqr_sense", "pcg_sense"] {
            let (x, _) = p.solve(name, &opts, 1).unwrap();
            for i in 0..items {
                let own = p.item(i);
                let want = least_squares(&own.dense(), &own.y, 0.05);
                let got = &x[i * 48..(i + 1) * 48];
                assert!(off(got, &want) < 5e-5, "{name} {i}: {}", off(got, &want));
            }
        }
    }
}

/// POGM and FISTA minimise one objective.
#[test]
fn pogm_reaches_fistas_minimum() {
    let p = Problem::new((1, 3, 1), (16, 16));
    let opts = [
        ("lam", num(0.02)),
        ("levels", Meta::Int(2)),
        ("max_iter", Meta::Int(600)),
        ("tol", num(1e-6)),
    ];
    let (want, _) = p.solve("l1_wavelet", &opts, 1).unwrap();
    let (x, _) = p.solve("pogm_l1_wavelet", &opts, 1).unwrap();
    assert!(off(&x, &want) < 1e-3, "pogm: {}", off(&x, &want));
}

/// A real, smooth image is its own phase estimate: both partial-Fourier methods return it.
#[test]
fn a_real_image_is_recovered_from_partial_lines() {
    let (h, w) = (32, 32);
    let mut p = Problem::new((1, 1, 1), (h, w));
    let image: Vec<C32> = (0..h * w)
        .map(|e| {
            let (r, c) = ((e / w) as f32 - 16.0, (e % w) as f32 - 16.0);
            C32::new((-(r * r + c * c) / 12.0).exp(), 0.0)
        })
        .collect();
    p.y = image.clone();
    crate::kernels::fft::fft2c(&mut p.y, (h, w, 1), crate::kernels::fft::Dir::Forward, 1).unwrap();
    // 20 of 32 columns: 16 - 4 .. 16 + 15.
    p.mask = (0..h * w)
        .map(|e| f32::from(u8::from(e % w >= 12)))
        .collect();
    for name in ["homodyne", "pocs_pf"] {
        let given = [("pe_axis".to_string(), text("w"))];
        let mut shape = p.shape();
        shape.maps = false;
        let row = super::super::check::solver(name).unwrap();
        let q = super::super::check::hard(row, &shape, &given).unwrap();
        let mut slices = p.slices();
        slices.maps = None;
        let mut x = vec![C32::default(); h * w];
        super::super::run_cpu::solve(name, &shape, &q, &slices, vec![&mut x], 1).unwrap();
        assert!(off(&x, &image) < 1e-3, "{name}: {}", off(&x, &image));
    }
}

/// The five-point stencil is the differences and their adjoint, on either boundary.
#[test]
fn the_laplacian_is_the_adjoint_of_the_differences_after_them() {
    let ((h, w), n) = ((5, 7), 70);
    let x = draw(5, 2 * n);
    let s = CpuSpace::new(2, 3);
    for neumann in [false, true] {
        let mut want = vec![C32::default(); 2 * n];
        let mut d = vec![C32::default(); 2 * n];
        for (c, along) in [Along::H, Along::W].into_iter().enumerate() {
            let mut o = CpuVector::Own(d.clone());
            let op = |adjoint| Stencil {
                along,
                adjoint,
                neumann,
            };
            s.stencil(
                (h, w),
                n,
                op(false),
                (1.0, false),
                (&CpuVector::In(&x), 0),
                (&mut o, 0),
            )
            .unwrap();
            let mut back = CpuVector::Own(want.clone());
            s.stencil((h, w), n, op(true), (1.0, c > 0), (&o, 0), (&mut back, 0))
                .unwrap();
            want = back.get().to_vec();
            d = o.get().to_vec();
        }
        let mut got = CpuVector::Own(vec![C32::default(); 2 * n]);
        s.laplacian(
            (h, w),
            neumann,
            super::super::space::num(1.0),
            &CpuVector::In(&x),
            &mut got,
        )
        .unwrap();
        assert!(
            off(got.get(), &want) < 1e-6,
            "neumann={neumann}: {}",
            off(got.get(), &want)
        );
    }
}

/// `arg x` is taken in f64 and rounded once, as `sv_project` does on CUDA.
#[test]
fn the_angle_is_the_f64_arctangent() {
    let n = 100_000;
    let s = CpuSpace::new(1, 1);
    let mut x = CpuVector::Own(draw(3, n));
    let want: Vec<f32> = (x.get().iter())
        .map(|v| f64::from(v.im).atan2(f64::from(v.re)) as f32)
        .collect();
    s.project(Set::Angle, None, &mut x).unwrap();
    assert!(x.get().iter().map(|v| v.re).eq(want));
}

/// `x = k x`, no projection: k = 2 moves away every cycle, k = 1/2 closes in.
struct Times(f64);

impl<'a> Prox<CpuSpace<'a>> for Times {
    fn value(&mut self, _: &CpuSpace<'a>, _: &CpuVector<'a>, _: &CpuScalars) -> Result<()> {
        Ok(())
    }

    fn prox(&mut self, s: &CpuSpace<'a>, _: &CpuScalars, x: &mut CpuVector<'a>) -> Result<()> {
        s.scale(constant(self.0), x)
    }
}

/// A watched solve of `Times(k)`, `step` cycles per call of `advance`: status, squared relative
/// change and the iterate over the start.
fn watched(k: f64, step: usize) -> (f64, f64, C32) {
    let s = CpuSpace::new(1, 1);
    let x0 = CpuVector::Own(draw(4, 16));
    let rule = Rule {
        max_iter: 8,
        tol: 0.0,
        check_every: 1,
        early_exit: false,
    };
    let mut f = Pocs::start(&s, 16, rule, &x0)
        .unwrap()
        .watched(&s, 16)
        .unwrap();
    while f.advance(&s, step, &mut [&mut Times(k)]).unwrap() {}
    let read = |v: &CpuScalars| s.read(v).unwrap().unwrap()[0];
    let change = read(&f.gate.size2) / read(&f.gate.reference2);
    (read(&f.gate.status), change, f.x.get()[0] / x0.get()[0])
}

#[test]
fn a_diverged_item_reports_the_change_of_the_iterate_it_gives_back() {
    // The first change is the smallest: 2 x0, of which it moved half.
    let (state, change, over) = watched(2.0, 8);
    assert_eq!(state, status::DIVERGED);
    assert!((change - 0.25).abs() < 1e-6, "{change}");
    assert!((over - C32::new(2.0, 0.0)).norm() < 1e-6, "{over}");
}

#[test]
fn a_watched_solve_in_pieces_counts_the_same_rises() {
    let whole = watched(0.5, 8);
    assert_eq!(whole.0, 0.0);
    assert_eq!(watched(0.5, 1), whole);
}
