//! `converged` means converged: the true residual, empty data, steps below float32 and a norm that
//! is no underestimate.

use super::super::algo::power::{Source, norm2};
use super::super::check::{hard, solver};
use super::super::meta::{Input, Sampling, SolverMeta};
use super::super::methods::{STATS, Stat, solvers};
use super::super::ops::Operator;
use super::super::params;
use super::super::run_cpu::solve;
use super::super::space::{C32, Space};
use super::super::space_cpu::{CpuSpace, CpuVector};
use super::certificate_splitting::OWN;
use super::{C64, Problem, draw, norm, wide};
use crate::core::error::Result;
use crate::core::meta::Meta;

fn at(r: &[f64], k: Stat, i: usize) -> f64 {
    r[k as usize * r.len() / STATS.len() + i]
}

/// `||A^H y - (A^H A + mu) x|| / ||A^H y||` of a one-item problem in float64.
fn residual(p: &Problem, x: &[C32], mu: f64) -> f64 {
    let a = p.dense();
    let left: Vec<C64> = (a.iter().zip(&p.y).enumerate())
        .map(|(k, (row, y))| {
            let ax: C64 = row.iter().zip(x).map(|(a, x)| a * wide(x)).sum();
            wide(y) * f64::from(p.mask[k % p.mask.len()]) - ax
        })
        .collect();
    let (mut r2, mut b2) = (0.0, 0.0);
    for (e, x) in x.iter().enumerate() {
        let back = |v: &mut dyn Iterator<Item = C64>| -> C64 {
            a.iter().zip(v).map(|(row, v)| row[e].conj() * v).sum()
        };
        r2 += (back(&mut left.iter().copied()) - wide(x) * mu).norm_sqr();
        b2 += back(&mut p.y.iter().map(wide)).norm_sqr();
    }
    (r2 / b2).sqrt()
}

/// From a start 10^4 times the solution the recurrence reaches `tol` long before `x` does.
#[test]
fn cg_converges_by_the_residual_of_its_image() {
    let p = Problem::new((1, 4, 1), (16, 12));
    let start: Vec<C32> = draw(77, 192).iter().map(|z| z * 1e4).collect();
    let mut shape = p.shape();
    shape.inputs.push(Input::InitialImage);
    for every in [1, 10] {
        let given: Vec<(String, Meta)> = [
            ("tol", Meta::Float(1e-6)),
            ("max_iter", Meta::Int(400)),
            ("check_every", Meta::Int(every)),
            ("mu", Meta::Float(0.05)),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_string(), v))
        .collect();
        let q = hard(solver("cg_sense").unwrap(), &shape, &given).unwrap();
        let mut a = p.slices();
        a.x_init = Some(&start);
        let mut x = vec![C32::default(); 192];
        let r = solve("cg_sense", &shape, &q, &a, vec![&mut x], 1).unwrap();
        let truth = residual(&p, &x, at(&r, Stat::Lam, 0));
        println!(
            "reported {:.2e}, true {truth:.2e}",
            at(&r, Stat::Residual, 0)
        );
        assert_eq!(at(&r, Stat::Status, 0), 1.0);
        assert!(truth <= 1.3e-6, "{truth:e}");
        assert!((at(&r, Stat::Residual, 0) - truth).abs() < 4e-7);
    }
}

#[test]
fn an_item_with_zero_maps_has_its_own_status_and_changes_no_other() {
    let mut p = Problem::new((3, 3, 1), (16, 16));
    p.maps[3 * 256..6 * 256].fill(C32::default());
    for name in ["zero_filled", "cg_sense", "l1_image"] {
        let o = options(solver(name).unwrap());
        let (x, r) = p.solve(name, &o, 1).unwrap();
        let status: Vec<f64> = (0..3).map(|i| at(&r, Stat::Status, i)).collect();
        assert_eq!(status, [1.0, 4.0, 1.0], "{name}");
        assert_eq!(norm(&x[256..512]), 0.0);
        let (one, _) = p.item(2).solve(name, &o, 1).unwrap();
        assert_eq!(one, x[512..], "{name}");
    }
}

/// Those of `tol`, `max_iter` and a required `lam` or `seed` that the row declares.
fn options(m: &SolverMeta) -> Vec<(&'static str, Meta)> {
    let differences = m
        .regularisers
        .iter()
        .any(|r| r.transform == "finite_differences");
    let lam = if differences { 0.005 } else { 0.05 };
    [
        ("tol", Meta::Float(1e-3)),
        ("max_iter", Meta::Int(300)),
        ("lam", Meta::Float(lam)),
        ("seed", Meta::Int(0)),
    ]
    .into_iter()
    .filter(|(k, _)| {
        (m.specs()).any(|s| {
            s.name == *k && (!["lam", "seed"].contains(k) || s.default == params::Default::Required)
        })
    })
    .collect()
}

/// The methods that read maps and make an image, without the low-rank rows: coupled rows that list no
/// certificate of their own need frames, and `tests/test_solvers_lowrank*.py` holds them.
fn reconstructs_here(m: &SolverMeta) -> bool {
    let frames = !m.coupled.is_empty() && !OWN.contains(&m.name);
    // A row of uniform lattices refuses the problem's mask; its own tests hold the same properties.
    super::certificate::sense_image(m) && m.sampling != Sampling::Uniform && !frames
}

/// Every method, with its optional start and reference where it takes them.
#[test]
fn an_item_with_all_zero_data_or_maps_has_no_signal_and_a_zero_image() {
    let mut p = Problem::new((3, 3, 1), (16, 16));
    p.y[..3 * 256].fill(C32::default());
    p.maps[3 * 256..6 * 256].fill(C32::default());
    let guess = draw(31, 3 * 256);
    // The reconstructions that read maps; the partial-Fourier rows need a line mask and have
    // theirs in certificate_splitting.
    let here = |m: &&SolverMeta| reconstructs_here(m);
    for m in solvers().filter(here) {
        let o: Vec<(String, Meta)> = options(m)
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();
        let mut shape = p.shape();
        shape.axes = vec![1; m.coupled.len()];
        let mut a = p.slices();
        for (input, slot) in [
            (Input::InitialImage, &mut a.x_init),
            (Input::ReferenceImage, &mut a.x_ref),
        ] {
            if m.takes(input) {
                shape.inputs.push(input);
                *slot = Some(&guess);
            }
        }
        let q = hard(m, &shape, &o).unwrap();
        let mut x = vec![C32::new(f32::NAN, 1.0); 3 * 256];
        let r = solve(m.name, &shape, &q, &a, vec![&mut x], 1).unwrap();
        let status: Vec<f64> = (0..2).map(|i| at(&r, Stat::Status, i)).collect();
        assert_eq!(status, [4.0, 4.0], "{}", m.name);
        assert_eq!(norm(&x[..512]), 0.0, "{}", m.name);
        assert_ne!(at(&r, Stat::Status, 2), 4.0, "{}", m.name);
        assert!(norm(&x[512..]) > 0.0, "{}", m.name);
    }
}

#[test]
fn an_empty_mask_is_refused_without_the_python_checks() {
    let mut p = Problem::new((2, 3, 1), (16, 16));
    p.mask = [p.mask.clone(), vec![0.0; 256]].concat();
    p.lead.items = 2;
    let here = |m: &&SolverMeta| reconstructs_here(m);
    for m in solvers().filter(here) {
        // `Problem::solve` declares no coupled axis; certificate_splitting solves those rows.
        // A `blank_items` method ends a plane with an empty mask as `no_signal`.
        if !m.coupled.is_empty() || m.blank_items {
            continue;
        }
        let e = p.solve(m.name, &options(m), 1).unwrap_err().to_string();
        assert!(
            e.contains(m.name) && e.contains("item 1 has no sample"),
            "{e}"
        );
    }
}

#[test]
fn a_step_is_neither_too_long_nor_too_short_to_count() {
    let p = Problem::new((1, 3, 1), (16, 16));
    let with = |l: f64, tol: f64| {
        let o = [
            ("lam", Meta::Float(0.02)),
            ("lipschitz", Meta::Float(l)),
            ("tol", Meta::Float(tol)),
            ("max_iter", Meta::Int(50)),
        ];
        p.solve("l1_image", &o, 1)
    };
    let free = [("lam", Meta::Float(0.02))];
    let own = at(
        &p.solve("l1_image", &free, 1).unwrap().1,
        Stat::Lipschitz,
        0,
    );
    let e = with(0.6 * own, 1e-3).unwrap_err().to_string();
    assert!(e.contains("below the bound"), "{e}");
    assert!(with(own, 1e-3).is_ok());
    let (_, r) = with(1e9 * own, 1e-3).unwrap();
    assert_eq!(
        at(&r, Stat::Status, 0),
        0.0,
        "a step of nothing is no convergence"
    );
    assert!(at(&r, Stat::Residual, 0) > 1e-3);
}

/// `diag(d)` without a closed bound.
struct Diagonal(Vec<f32>);

impl<'a> Operator<CpuSpace<'a>> for Diagonal {
    fn image_len(&self) -> usize {
        self.0.len()
    }
    fn data_len(&self) -> usize {
        self.0.len()
    }
    fn forward(&mut self, _: &CpuSpace, _: &CpuVector, _: &mut CpuVector) -> Result<()> {
        unreachable!()
    }
    fn adjoint(&mut self, _: &CpuSpace, _: &CpuVector, _: &mut CpuVector) -> Result<()> {
        unreachable!()
    }
    fn normal(&mut self, _: &CpuSpace, x: &CpuVector, y: &mut CpuVector) -> Result<()> {
        let CpuVector::Own(y) = y else { unreachable!() };
        (y.iter_mut().zip(x.get()).zip(&self.0)).for_each(|((y, x), d)| *y = x * d);
        Ok(())
    }
    fn misfit(
        &mut self,
        _: &CpuSpace<'a>,
        _: Option<&CpuVector<'a>>,
        _: &CpuVector<'a>,
        _: &<CpuSpace<'a> as Space>::Scalars,
    ) -> Result<()> {
        unreachable!()
    }
    fn bound(&mut self, _: &CpuSpace<'a>, _: &<CpuSpace<'a> as Space>::Scalars) -> Result<bool> {
        Ok(false)
    }
}

/// One eigenvalue 1 over 10^5 at 0.9 is out of the reach of 30 rounds.
#[test]
fn an_estimated_norm_is_not_below_the_norm_of_a_clustered_spectrum() {
    let s = CpuSpace::new(1, 1);
    let out = s.scalars(0.0).unwrap();
    let n = 100_000;
    let ramp = move |e: usize| (e as f32 + 1.0) / n as f32;
    type Entry = Box<dyn Fn(usize) -> f32>;
    let spectra: [(&str, Entry); 3] = [
        (
            "one over a cluster",
            Box::new(|e| if e == 7 { 1.0 } else { 0.9 }),
        ),
        ("even", Box::new(ramp)),
        ("one alone", Box::new(|e| if e == 7 { 1.0 } else { 0.0 })),
    ];
    for (what, d) in spectra {
        for seed in 0..5 {
            let mut a = Diagonal((0..n).map(&d).collect());
            assert_eq!(
                norm2(&s, &mut a, seed, &out).unwrap(),
                Source::PowerIteration
            );
            let got = out.get()[0];
            println!("{what}: {got:.3}");
            assert!((1.0..1.45).contains(&got), "{what}: {got}");
        }
    }
}
