//! The Krylov solvers on dense systems with a known solution, the blocks of coils against the whole
//! operator, and the band operations against their definitions in float64.

use super::Ops as _;
use super::bands::{Band, Bands as _, Curve, Damp, GRID};
use super::blocks::Blocks;
use super::{bicgstab, gmres};
use crate::solvers::algo::stop::Rule;
use crate::solvers::methods::cg_sense::Start;
use crate::solvers::ops::{Operator, sense::Sense};
use crate::solvers::space::{C32, Space, status};
use crate::solvers::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use crate::solvers::tests::{C64, Problem, draw, inner, off, wide};

const N: usize = 24;

/// A well-conditioned matrix that is not Hermitian: `3 I` plus `turn` i and random entries.
fn matrix(seed: u64) -> Vec<C64> {
    let mut a: Vec<C64> = draw(seed, N * N).iter().map(|z| wide(z) * 0.25).collect();
    for i in 0..N {
        a[i * N + i] += C64::new(3.0, 1.0);
    }
    a
}

fn times(a: &[C64], x: &[C32], out: &mut [C32]) {
    for (row, o) in a.chunks(N).zip(out) {
        let v: C64 = row.iter().zip(x).map(|(a, x)| a * wide(x)).sum();
        *o = C32::new(v.re as f32, v.im as f32);
    }
}

/// Two items, the second already solved: `(x of the first, statuses, the residuals)`.
fn run(
    which: &str,
    a: &[C64],
    truth: &[C32],
    (tol, max_iter): (f64, usize),
) -> (Vec<C32>, Vec<f64>) {
    let s = CpuSpace::new(2, 1);
    let mut b = vec![C32::default(); 2 * N];
    times(a, truth, &mut b[..N]);
    let mut x = CpuVector::Own(vec![C32::default(); 2 * N]);
    let mut apply = |_: &CpuSpace<'_>, x: &CpuVector<'_>, y: &mut CpuVector<'_>| {
        for (x, y) in x.get().chunks(N).zip(y.get_mut()?.chunks_mut(N)) {
            times(a, x, y);
        }
        Ok(())
    };
    let start = Start {
        n: N,
        rule: Rule {
            max_iter,
            tol,
            check_every: 1,
            early_exit: true,
        },
        x: &mut x,
        from_zero: true,
    };
    let b = CpuVector::In(&b);
    let gate = match which {
        "gmres" => gmres::solve(&s, 6, &mut apply, &b, start),
        _ => bicgstab::solve(&s, &mut apply, &b, start),
    }
    .unwrap();
    let state = (0..2).map(|i| gate.status.at(i)).collect();
    (x.get()[..N].to_vec(), state)
}

#[test]
fn gmres_and_bicgstab_solve_a_system_that_is_not_hermitian() {
    let (a, truth) = (matrix(5), draw(6, N));
    for which in ["gmres", "bicgstab"] {
        let (x, state) = run(which, &a, &truth, (1e-5, 60));
        assert_eq!(state[0], status::CONVERGED, "{which}");
        let far = off(&x, &truth);
        assert!(far <= 3e-5, "{which}: {far:e}");
    }
}

#[test]
fn a_cycle_of_all_dimensions_solves_exactly_and_an_early_breakdown_is_survived() {
    let s = CpuSpace::new(1, 1);
    // N = 2 I: the Krylov space of any vector has one dimension.
    let truth = draw(9, N);
    let b: Vec<C32> = truth.iter().map(|z| z * 2.0).collect();
    let mut x = CpuVector::Own(vec![C32::default(); N]);
    let start = Start {
        n: N,
        rule: Rule {
            max_iter: 1,
            tol: 1e-6,
            check_every: 1,
            early_exit: true,
        },
        x: &mut x,
        from_zero: true,
    };
    let mut double = |_: &CpuSpace<'_>, x: &CpuVector<'_>, y: &mut CpuVector<'_>| {
        for (y, x) in y.get_mut()?.iter_mut().zip(x.get()) {
            *y = x * 2.0;
        }
        Ok(())
    };
    let gate = gmres::solve(&s, 5, &mut double, &CpuVector::In(&b), start).unwrap();
    assert_eq!(gate.status.at(0), status::CONVERGED);
    assert!(off(x.get(), &truth) <= 1e-6);
}

fn own(n: usize) -> CpuVector<'static> {
    CpuVector::Own(vec![C32::default(); n])
}

#[test]
fn the_blocks_of_coils_add_up_to_the_operator() {
    let p = Problem::new((2, 5, 1), (8, 12));
    let (c, s) = (p.shape().coils, CpuSpace::new(2, 1));
    let maps = CpuVector::In(&p.maps);
    let mask = || (CpuWeights::In(&p.mask), p.lead);
    let mut whole = Sense::new(&s, c, Some(CpuVector::In(&p.maps)), mask()).unwrap();
    let mut cut = Blocks::new(&s, c, Some(&maps), mask(), 3).unwrap();
    let (n, m) = (whole.image_len(), whole.data_len());
    let (x, y) = (draw(1, 2 * n), draw(2, 2 * m));
    let (xv, yv) = (CpuVector::In(&x), CpuVector::In(&y));
    for (what, len) in [("forward", m), ("adjoint", n), ("normal", n), ("rhs", n)] {
        let (mut a, mut b) = (own(2 * len), own(2 * len));
        match what {
            "forward" => {
                whole.forward(&s, &xv, &mut a).unwrap();
                Operator::forward(&mut cut, &s, &xv, &mut b).unwrap();
            }
            "adjoint" => {
                whole.adjoint(&s, &yv, &mut a).unwrap();
                Operator::adjoint(&mut cut, &s, &yv, &mut b).unwrap();
            }
            "normal" => {
                whole.normal(&s, &xv, &mut a).unwrap();
                Operator::normal(&mut cut, &s, &xv, &mut b).unwrap();
            }
            _ => {
                whole.rhs(&s, &yv, &mut a).unwrap();
                cut.rhs(&s, &yv, &mut b).unwrap();
            }
        }
        let far = off(b.get(), a.get());
        assert!(far <= 1e-6, "{what}: {far:e}");
    }
    // Each block's adjoint is its own, and its bound holds.
    let (bound, spare) = (s.scalars(0.0).unwrap(), s.scalars(0.0).unwrap());
    for b in 0..cut.len() {
        let len = 2 * cut.data_len(b);
        let v = draw(7 + b as u64, len);
        let mut back = own(2 * n);
        cut.adjoint(&s, b, &CpuVector::Own(v.clone()), &mut back)
            .unwrap();
        let ax = cut.forward(&s, b, &xv).unwrap().get().to_vec();
        let (l, r) = (inner(&ax, &v), inner(&x, back.get()));
        assert!((l - r).norm() <= 1e-5 * l.norm(), "{b}: {l} {r}");
        cut.bound_of(&s, b, (&bound, &spare)).unwrap();
        for i in 0..2 {
            let size = |v: &[C32]| inner(v, v).re;
            let part = &ax[i * len / 2..][..len / 2];
            assert!(size(part) <= bound.at(i) * size(&x[i * n..][..n]) * (1.0 + 1e-6));
        }
    }
}

#[test]
fn the_curves_are_the_derivatives_of_the_smoothed_norm() {
    let (n, eps) = (40usize, 0.09f64);
    let s = CpuSpace::new(1, 1);
    let e = s.scalars(eps).unwrap();
    let (u, v) = (draw(1, 2 * n), draw(2, 2 * n));
    let at = |t: f64| -> Vec<C64> {
        u.iter()
            .zip(&v)
            .map(|(u, v)| wide(u) + wide(v) * t)
            .collect()
    };
    let value = |x: &[C64]| -> f64 {
        (0..n)
            .map(|k| (x[k].norm_sqr() + x[k + n].norm_sqr() + eps).sqrt())
            .sum()
    };
    let curve = |kind: Curve, a: &[C32], b: &[C32]| {
        let mut o = own(2 * n);
        s.curve(kind, &e, &CpuVector::In(a), &CpuVector::In(b), &mut o)
            .unwrap();
        o.get().to_vec()
    };
    let h = 1e-3;
    let (up, mid, down) = (value(&at(h)), value(&at(0.0)), value(&at(-h)));
    let slope = inner(&curve(Curve::Weight, &u, &u), &v).re;
    let bend = inner(&curve(Curve::Hessian, &u, &v), &v).re;
    assert!((slope - (up - down) / (2.0 * h)).abs() <= 1e-4 * slope.abs().max(1.0));
    assert!((bend - (up - 2.0 * mid + down) / (h * h)).abs() <= 1e-3 * bend);
    let root = curve(Curve::Root, &u, &u);
    assert!((inner(&root, &root).re - mid).abs() <= 1e-5 * mid);
    let peak = curve(Curve::Peak, &u, &u)
        .iter()
        .map(|z| z.re)
        .fold(0.0, f32::max);
    let least = (0..n)
        .map(|k| u[k].norm_sqr() + u[k + n].norm_sqr())
        .fold(f32::MAX, f32::min);
    assert!((f64::from(peak) - 1.0 / (f64::from(least) + eps).sqrt()).abs() <= 1e-5);
}

#[test]
fn a_band_takes_the_threshold_of_least_risk_and_its_own_correction() {
    let plane = (16, 16);
    let bands = Band::all(plane, 2);
    assert_eq!(bands.iter().map(Band::count).sum::<usize>(), 256);
    let r = draw(4, 256);
    let s = CpuSpace::new(1, 1);
    let tau = 0.7;
    for fitted in [false, true] {
        let (mut g, mut next) = (own(256), own(256));
        let (mut t, mut work) = (vec![0.0; 7], vec![0.0; GRID]);
        let job = Damp {
            width: 16,
            index: (6, 7),
            band: bands[6],
            fitted,
        };
        s.damp(
            &job,
            (&CpuVector::In(&r), &vec![tau; 7]),
            &mut t,
            &mut work,
            (&mut g, &mut next),
        )
        .unwrap();
        let inside: Vec<usize> = (0..256).filter(|e| e / 16 >= 8 && e % 16 >= 8).collect();
        assert_eq!(inside.len(), bands[6].count());
        let soft = |z: C64, t: f64| z * (1.0 - t / z.norm()).max(0.0);
        let mean = |t: f64| -> f64 {
            (inside
                .iter()
                .map(|&e| wide(&r[e]).norm())
                .filter(|a| *a > t))
            .map(|a| 1.0 - t / (2.0 * a))
            .sum::<f64>()
                / inside.len() as f64
        };
        // Stein: E ||g - w||^2 = E ||g - r||^2 - n tau + 2 tau n alpha.
        let risk = |t: f64| -> f64 {
            let moved: f64 = inside
                .iter()
                .map(|&e| {
                    let z = wide(&r[e]);
                    (soft(z, t) - z).norm_sqr()
                })
                .sum();
            moved + 2.0 * tau * inside.len() as f64 * mean(t)
        };
        let tried: Vec<f64> = (0..GRID).map(|j| job.threshold(j) * tau.sqrt()).collect();
        let best = tried
            .iter()
            .copied()
            .min_by(|a, b| risk(*a).total_cmp(&risk(*b)))
            .unwrap();
        assert!((t[6] - best).abs() <= 1e-9, "{} {best}", t[6]);
        let alpha = mean(best);
        let d: Vec<C64> = inside
            .iter()
            .map(|&e| {
                let z = wide(&r[e]);
                soft(z, best) - z * alpha
            })
            .collect();
        let dot: f64 = inside
            .iter()
            .zip(&d)
            .map(|(&e, d)| (wide(&r[e]).conj() * d).re)
            .sum();
        let c = match fitted {
            true => dot / d.iter().map(|z| z.norm_sqr()).sum::<f64>(),
            false => 1.0 / (1.0 - alpha),
        };
        for (&e, d) in inside.iter().zip(&d) {
            assert!((wide(&next.get()[e]) - d * c).norm() <= 1e-5, "{fitted}");
        }
        assert!(
            next.get()[0].norm() == 0.0 && g.get()[0].norm() == 0.0,
            "outside the band"
        );
    }
}

#[test]
fn a_small_least_squares_problem_with_a_zero_column_stays_finite() {
    let s = CpuSpace::new(1, 1);
    let (beta2, on) = (s.scalars(4.0).unwrap(), s.scalars(1.0).unwrap());
    let mut h = s.small(2 * 3 * 2).unwrap();
    let mut y = s.small(6).unwrap();
    // H = [[2, 0], [0, 0], [0, 0]]: only the first unknown is determined.
    h[0] = 2.0;
    s.least_squares(2, (&beta2, &on), &mut h, &mut y).unwrap();
    assert_eq!(&y[..4], [1.0, 0.0, 0.0, 0.0]);
}
