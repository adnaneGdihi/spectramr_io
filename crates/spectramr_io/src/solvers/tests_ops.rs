//! The operator, the norm estimate, the regularisers and the scalar table.

use super::super::algo::power::{Source, norm2, power};
use super::super::ops::{Operator, sense::Sense};
use super::super::reg::{Prox, Split, l1::L1, l2::L2, wavelet::L1Wavelet};
use super::super::space::{C32, Op, Space, status};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::{C64, Lead, Problem, draw, inner, norm, off, wide};
use crate::kernels::wavelet::Bank;

fn sense<'a>(s: &CpuSpace<'a>, p: &'a Problem) -> Sense<CpuSpace<'a>> {
    let mask = (CpuWeights::In(&p.mask), p.lead);
    Sense::new(s, p.c, Some(CpuVector::In(&p.maps)), mask).unwrap()
}

#[test]
fn a_matches_its_dense_matrix_and_its_adjoint_and_normal_match_it() {
    for sets in [1, 2] {
        for shape in [(4, 6), (5, 7)] {
            let p = Problem::new((1, 3, sets), shape);
            let s = CpuSpace::new(1, 1);
            let mut a = sense(&s, &p);
            let x = draw(8, a.image_len());
            let (mut y, mut back, mut n) = (
                s.vector(a.data_len()).unwrap(),
                s.vector(a.image_len()).unwrap(),
                s.vector(a.image_len()).unwrap(),
            );
            a.forward(&s, &CpuVector::In(&x), &mut y).unwrap();
            let want: Vec<C32> = (p.dense().iter())
                .map(|r| r.iter().zip(&x).map(|(a, x)| a * wide(x)).sum::<C64>())
                .map(|z| C32::new(z.re as f32, z.im as f32))
                .collect();
            assert!(off(y.get(), &want) < 1e-6, "{sets} sets {shape:?}");
            a.adjoint(&s, &CpuVector::In(&p.y), &mut back).unwrap();
            let (l, r) = (inner(y.get(), &p.y), inner(&x, back.get()));
            assert!((l - r).norm() < 1e-5 * l.norm(), "{l} {r}");
            a.normal(&s, &CpuVector::In(&x), &mut n).unwrap();
            a.adjoint(&s, &y, &mut back).unwrap();
            assert!(off(n.get(), back.get()) < 1e-6);
        }
    }
}

#[test]
fn weights_reach_the_right_hand_side_squared_and_the_normal_operator() {
    let mut p = Problem::new((2, 3, 1), (8, 6));
    p.mask = draw(9, 2 * 48).iter().map(|z| z.re.abs()).collect();
    p.lead = Lead {
        items: 2,
        frames: 1,
    };
    let s = CpuSpace::new(2, 2);
    let mut a = sense(&s, &p);
    let (mut b, mut c) = (s.vector(48).unwrap(), s.vector(48).unwrap());
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    let wy: Vec<C32> = (p.y.iter().enumerate())
        .map(|(e, v)| v * p.mask[e / 144 * 48 + e % 48])
        .collect();
    a.adjoint(&s, &CpuVector::In(&wy), &mut c).unwrap();
    assert!(off(b.get(), c.get()) < 1e-6);
}

#[test]
fn the_bound_is_never_below_the_power_iteration_and_meets_it_on_full_data() {
    let s = CpuSpace::new(2, 1);
    let (bound, est) = (s.scalars(0.0).unwrap(), s.scalars(0.0).unwrap());
    for coils in [1, 4] {
        let p = Problem::new((2, coils, 1), (16, 12));
        let mut a = sense(&s, &p);
        assert_eq!(norm2(&s, &mut a, 0, &bound).unwrap(), Source::Bound);
        let apply = |s: &CpuSpace, x: &CpuVector, y: &mut CpuVector| a_normal(&p, s, x, y);
        power(&s, 192, (300, 7), apply, &est).unwrap();
        for (b, e) in bound.get().iter().zip(est.get()) {
            assert!(e <= *b * (1.0 + 1e-6), "{coils} coils: {e} over {b}");
        }
    }
    // Every sample measured: A^H A is S^H S pixel by pixel, and the bound is its norm.
    for sets in [1, 2] {
        let mut p = Problem::new((2, 3, sets), (8, 6));
        p.mask.fill(1.0);
        norm2(&s, &mut sense(&s, &p), 0, &bound).unwrap();
        let apply = |s: &CpuSpace, x: &CpuVector, y: &mut CpuVector| a_normal(&p, s, x, y);
        power(&s, 48 * sets, (2000, 7), apply, &est).unwrap();
        for (b, e) in bound.get().iter().zip(est.get()) {
            assert!((b - e).abs() < 1e-2 * b, "{sets} sets: {e} against {b}");
        }
    }
    // Diagonal: the largest entry, whatever the start.
    let d: Vec<f32> = (0..8).map(|i| 1.0 + i as f32).collect();
    let apply = |_: &CpuSpace, x: &CpuVector, y: &mut CpuVector| {
        let CpuVector::Own(y) = y else { unreachable!() };
        for (e, (y, x)) in y.iter_mut().zip(x.get()).enumerate() {
            *y = x * d[e % 8];
        }
        Ok(())
    };
    power(&s, 8, (200, 1), apply, &est).unwrap();
    assert!(
        est.get().iter().all(|v| (v - 8.0).abs() < 1e-5),
        "{:?}",
        est.get()
    );
}

fn a_normal(
    p: &Problem,
    s: &CpuSpace,
    x: &CpuVector,
    y: &mut CpuVector,
) -> crate::core::error::Result<()> {
    let CpuVector::Own(y) = y else { unreachable!() };
    let q = CpuSpace::new(s.items(), 1);
    let (mut a, mut out) = (sense(&q, p), q.vector(p.c.image())?);
    a.normal(&q, &CpuVector::In(x.get()), &mut out)?;
    y.copy_from_slice(out.get());
    Ok(())
}

/// `1/2 ||u - v||^2 + step R(u)` for one item.
fn moreau<R: Prox<CpuSpace<'static>>>(r: &mut R, step: f64, u: &[C32], v: &[C32]) -> f64 {
    let s = CpuSpace::new(1, 1);
    let out = s.scalars(0.0).unwrap();
    r.value(&s, &CpuVector::Own(u.to_vec()), &out).unwrap();
    let d: Vec<C32> = u.iter().zip(v).map(|(u, v)| u - v).collect();
    0.5 * norm(&d).powi(2) + step * out.get()[0]
}

fn prox_is_the_minimiser<R: Prox<CpuSpace<'static>>>(what: &str, r: &mut R) {
    let s = CpuSpace::new(1, 1);
    let v = draw(4, 256);
    let mut u = CpuVector::Own(v.clone());
    r.prox(&s, &s.scalars(0.7).unwrap(), &mut u).unwrap();
    let u = u.get().to_vec();
    let best = moreau(r, 0.7, &u, &v);
    for k in 0..40 {
        for size in [1e-2, 1e-1, 1.0] {
            let t: Vec<C32> = (u.iter().zip(draw(100 + k, 256)))
                .map(|(u, d)| u + d * size)
                .collect();
            let there = moreau(r, 0.7, &t, &v);
            // The objective is 1-strongly convex: a minimiser leaves at least this gap.
            let gap = 0.5 * off(&t, &u).powi(2) * norm(&u).powi(2);
            assert!(
                there - best > 0.99 * gap - 1e-4,
                "{what}: {there} {best} {gap}"
            );
        }
    }
}

#[test]
fn every_prox_minimises_its_objective() {
    let s = CpuSpace::new(1, 1);
    let lam = || s.scalars(0.8).unwrap();
    prox_is_the_minimiser("l1", &mut L1::new(&s, lam(), (16, 16), 256).unwrap());
    prox_is_the_minimiser("l2", &mut L2::new(&s, lam()).unwrap());
    for coarse in [false, true] {
        let bank = Bank::new("db4", 1).unwrap();
        let mut r = L1Wavelet::new(&s, lam(), bank, (16, 16), 256, coarse).unwrap();
        prox_is_the_minimiser("wavelet", &mut r);
    }
}

/// Moreau: `x = prox_{lam g}(x) + K^H clip(K x)` for `R = lam ||K x||_1` with `K` unitary.
#[test]
fn the_dual_prox_is_the_rest_of_the_prox() {
    let s = CpuSpace::new(1, 1);
    let bank = Bank::new("db2", 2).unwrap();
    let lam = s.scalars(0.8).unwrap();
    let mut r = L1Wavelet::new(&s, lam, bank, (16, 16), 256, false).unwrap();
    let one = s.scalars(1.0).unwrap();
    let v = draw(4, 256);
    let mut p = CpuVector::Own(v.clone());
    r.prox(&s, &one, &mut p).unwrap();
    let (mut u, mut back) = (s.vector(256).unwrap(), s.vector(256).unwrap());
    r.analyse(&s, &CpuVector::In(&v), &mut u).unwrap();
    r.dual_prox(&s, &one, &mut u).unwrap();
    r.synthesise(&s, &u, &mut back).unwrap();
    let sum: Vec<C32> = p.get().iter().zip(back.get()).map(|(a, b)| a + b).collect();
    assert!(off(&sum, &v) < 1e-6);
}

#[test]
fn the_scalar_operations_guard_what_they_say() {
    let nan = f64::NAN;
    let f = |op: Op, a, b| op.apply(a, b);
    assert_eq!(
        [
            f(Op::Div, 1.0, 0.0),
            f(Op::Div, 1.0, -2.0),
            f(Op::Div, nan, 1.0)
        ],
        [0.0; 3]
    );
    assert_eq!(
        [
            f(Op::Div, 1.0, 4.0),
            f(Op::Gate, nan, 0.0),
            f(Op::GateOne, 5.0, 0.0)
        ],
        [0.25, 0.0, 1.0]
    );
    assert_eq!(
        [
            f(Op::First, 2.0, 1.0),
            f(Op::First, 0.0, 1.0),
            f(Op::IsZero, 0.0, 0.0)
        ],
        [2.0, 1.0, 1.0]
    );
    let ends = [
        f(Op::Within, 1.0, 1.0),
        f(Op::Within, nan, 1.0),
        f(Op::Within, 2.0, 1.0),
        f(Op::Curvature, 0.0, 1.0),
        f(Op::Curvature, 0.0, 0.0),
        f(Op::Curvature, 3.0, nan),
    ];
    use status::*;
    assert_eq!(
        ends,
        [
            CONVERGED, NONFINITE, MAX_ITER, BREAKDOWN, CONVERGED, NONFINITE
        ]
    );
}

/// The lanes of `peak` and `peak_power` against the plain folds, on lengths with a remainder, and
/// a NaN anywhere wins.
#[test]
fn the_peaks_equal_a_plain_fold() {
    use crate::solvers::cpu_loops as lp;
    for n in [1, 7, 8, 21, 40] {
        let mut x = draw(5, n);
        let plain = |x: &[C32]| x.iter().map(|z| wide(z).norm_sqr()).fold(0.0, f64::max);
        assert_eq!(lp::peak(&x), plain(&x).sqrt());
        let (sets, coils) = (1, 3);
        let maps = draw(6, coils * n);
        let power = |p: usize| -> f64 {
            (0..coils).fold(0.0, |s, k| s + wide(&maps[k * n + p]).norm_sqr())
        };
        let most = (0..n).map(power).fold(0.0, f64::max);
        assert_eq!(lp::peak_power((sets, coils), &maps, n, 0..n), most);
        x[n - 1].im = f32::NAN;
        assert!(lp::peak(&x).is_nan());
    }
}
