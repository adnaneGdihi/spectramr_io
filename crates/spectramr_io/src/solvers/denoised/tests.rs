//! The stepped methods with denoisers whose fixed point is known.

use super::host::HostSolve;
use crate::core::error::Result;
use crate::core::meta::Meta;
use crate::kernels::wavelet::Bank;
use crate::solvers::check::{hard, solver};
use crate::solvers::methods::{STATS, Stat};
use crate::solvers::reg::{Prox, wavelet::L1Wavelet};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};
use crate::solvers::tests::{Problem, least_squares, off};

type Options<'a> = &'a [(&'a str, Meta)];

fn begin(p: &Problem, name: &str, given: Options) -> HostSolve {
    let given: Vec<(String, Meta)> = (given.iter())
        .map(|(k, v)| (k.to_string(), v.clone()))
        .collect();
    let q = hard(solver(name).unwrap(), &p.shape(), &given).unwrap();
    HostSolve::start(name, &p.shape(), &q, &p.slices(), 2).unwrap()
}

fn stat(h: &HostSolve, k: Stat) -> Vec<f64> {
    let r = h.record();
    let items = r.len() / STATS.len();
    r[k as usize * items..][..items].to_vec()
}

fn drive(h: &mut HostSolve, d: impl Fn(&[C32]) -> Vec<C32>) -> Result<Vec<C32>> {
    while h.running() {
        let v = d(h.point());
        h.step(&v)?;
    }
    h.finish()
}

const LAM: f64 = 0.02;

/// Both make the same calls in the same order, so the iterates have the same bits.
#[test]
fn a_wavelet_threshold_gives_l1_wavelet_iteration_for_iteration() {
    let p = Problem::new((2, 3, 1), (16, 16));
    for momentum in ["none", "nesterov"] {
        let stop = |n: i64| {
            [
                ("momentum", Meta::Str(momentum.into())),
                ("tol", Meta::Float(0.0)),
                ("max_iter", Meta::Int(n)),
            ]
        };
        let mut h = begin(&p, "pnp_fista", &stop(9));
        let (s, n) = (CpuSpace::new(2, 1), 256);
        let (lam, step) = (s.scalars(0.0).unwrap(), s.scalars(0.0).unwrap());
        for e in 0..2 {
            lam.put(e, LAM * stat(&h, Stat::DataScale)[e]);
            step.put(e, stat(&h, Stat::Step)[e]);
        }
        let bank = Bank::new("db4", 1).unwrap();
        let mut r = L1Wavelet::new(&s, lam, bank, (16, 16), n, false).unwrap();
        for k in 1..=9 {
            let mut v = CpuVector::Own(h.point().to_vec());
            r.prox(&s, &step, &mut v).unwrap();
            assert_eq!(h.step(v.get()).unwrap(), k < 9);
            let mut given = stop(k).to_vec();
            given.push(("lam", Meta::Float(LAM)));
            given.push(("levels", Meta::Int(1)));
            let (want, rec) = p.solve("l1_wavelet", &given, 1).unwrap();
            assert!(h.finish().unwrap() == want, "{momentum} iteration {k}");
            let at = Stat::Iterations as usize * 2;
            assert_eq!(stat(&h, Stat::Iterations), rec[at..at + 2]);
            assert!(stat(&h, Stat::Objective).iter().all(|v| v.is_nan()));
        }
    }
}

/// `D(x) = a x` makes the fixed point the solution of `(A^H A + mu) x = A^H y`.
#[test]
fn a_linear_denoiser_gives_the_ridge_solution() {
    let p = Problem::new((1, 3, 1), (8, 6));
    let a = 0.6;
    let shrink = |v: &[C32]| v.iter().map(|z| z * a as f32).collect::<Vec<_>>();
    let stop = [
        ("tol", Meta::Float(1e-6)),
        ("max_iter", Meta::Int(4000)),
        ("lipschitz", Meta::None),
    ];
    let red = |form: &str| {
        let own = [("lam", Meta::Float(0.5)), ("form", Meta::Str(form.into()))];
        ("red", [own.to_vec(), stop.to_vec()].concat())
    };
    let calls = [
        red("fixed_point"),
        red("gradient"),
        (
            "pnp_admm",
            [vec![("rho", Meta::Float(0.5))], stop.to_vec()].concat(),
        ),
        ("pnp_fista", stop.to_vec()),
    ];
    for (name, given) in &calls {
        let mut h = begin(&p, name, given);
        let x = drive(&mut h, shrink).unwrap();
        let one = |k| stat(&h, k)[0];
        // The prox of `mu / 2 ||x||^2` with step `t` is `x / (1 + t mu)`.
        let mu = match *name {
            "red" => one(Stat::Lam) * (1.0 - a),
            "pnp_admm" => one(Stat::Rho) * (1.0 / a - 1.0),
            _ => (1.0 / a - 1.0) / one(Stat::Step),
        };
        let want = least_squares(&p.dense(), &p.y, mu);
        assert_eq!(one(Stat::Status), 1.0, "{name} converged");
        let err = off(&x, &want);
        assert!(err < 1e-4, "{name} {given:?}: {err}");
    }
}

/// The other item keeps its bits, and the one that ended its last finite iterate.
#[test]
fn a_denoiser_that_returns_nan_ends_its_item_alone() {
    let p = Problem::new((2, 3, 1), (8, 6));
    for (name, own) in [
        ("pnp_fista", vec![]),
        ("pnp_admm", vec![]),
        ("red", vec![("lam", Meta::Float(0.5))]),
    ] {
        let mut given = own.clone();
        given.extend([("tol", Meta::Float(0.0)), ("max_iter", Meta::Int(6))]);
        let run = |bad: bool| {
            let mut h = begin(&p, name, &given);
            for k in 0..6 {
                let mut v: Vec<C32> = h.point().iter().map(|z| z * 0.5).collect();
                if bad && k == 3 {
                    v[48] = C32::new(f32::NAN, 0.0);
                }
                h.step(&v).unwrap();
            }
            assert!(h.step(&[C32::default(); 96]).is_err(), "{name} has ended");
            let x = h.finish().unwrap();
            (x, stat(&h, Stat::Status), stat(&h, Stat::Iterations))
        };
        let ((good, _, _), (x, status, count)) = (run(false), run(true));
        assert!(x[..48] == good[..48], "{name}");
        assert!(x[48..].iter().all(|z| z.is_finite()), "{name}");
        assert_eq!((status, count[0]), (vec![0.0, 3.0], 6.0), "{name}");
    }
}

/// `finish` between two steps changes nothing the later ones read.
#[test]
fn looking_at_the_iterate_does_not_change_the_solve() {
    let p = Problem::new((1, 3, 1), (8, 6));
    for name in ["pnp_fista", "pnp_admm"] {
        let run = |look: bool| {
            let mut h = begin(&p, name, &[("max_iter", Meta::Int(5))]);
            while h.running() {
                if look {
                    h.finish().unwrap();
                }
                let v: Vec<C32> = h.point().iter().map(|z| z * 0.5).collect();
                h.step(&v).unwrap();
            }
            h.finish().unwrap()
        };
        assert!(run(true) == run(false), "{name}");
    }
}
