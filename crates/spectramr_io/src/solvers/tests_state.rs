//! An algorithm stopped, looked at and continued is the algorithm run through.

use super::super::algo::cg::Cg;
use super::super::algo::fista::{Fista, Options};
use super::super::algo::stop::Rule;
use super::super::ops::{Operator, sense::Sense};
use super::super::reg::{Prox, l1::L1};
use super::super::space::{C32, Op, Space, num, per};
use super::super::space_cpu::{CpuSpace, CpuVector, CpuWeights};
use super::Problem;
use crate::core::error::Result;

const RULE: Rule = Rule {
    max_iter: 23,
    tol: 0.0,
    check_every: 10,
    early_exit: true,
};

fn sense<'a>(s: &CpuSpace<'a>, p: &'a Problem) -> Sense<CpuSpace<'a>> {
    let (c, a) = (p.shape(), p.slices());
    let mask = (CpuWeights::In(a.mask), c.mask);
    Sense::new(s, c.coils, a.maps.map(CpuVector::In), mask).unwrap()
}

/// FISTA in calls of `chunk` iterations, or with the prox applied by the caller when it is 0, on a
/// new space for every call.
fn fista(p: &Problem, chunk: usize) -> Vec<C32> {
    let space = || CpuSpace::new(2, 1);
    let s = space();
    let mut a = sense(&s, p);
    let n = a.image_len();
    let (mut b, step) = (s.vector(n).unwrap(), s.scalars(0.0).unwrap());
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    assert!(a.bound(&s, &step).unwrap());
    s.map(Op::Div, num(1.0), per(&step), &step).unwrap();
    let mut r = L1::new(&s, s.scalars(0.02).unwrap(), (16, 12), n).unwrap();
    let o = Options {
        rule: RULE,
        momentum: true,
        restart: true,
    };
    let mut f = Fista::start(&s, n, o, &b, &step, &b).unwrap();
    loop {
        let s = space();
        let more = if chunk == 0 {
            f.gradient(&s, &mut a, &b, &step).unwrap();
            r.prox(&s, &step, &mut f.v).unwrap();
            f.accept(&s).unwrap()
        } else {
            f.advance(&s, chunk, (&mut a, &mut r), &b, &step).unwrap()
        };
        if !more {
            return f.x.get().to_vec();
        }
    }
}

#[test]
fn fista_in_pieces_and_with_an_outside_prox_has_the_bits_of_one_run() {
    let p = Problem::new((2, 3, 1), (16, 12));
    let whole = fista(&p, 23);
    for chunk in [1, 7, 0] {
        assert!(fista(&p, chunk) == whole, "chunks of {chunk}");
    }
}

fn cg<'a>(p: &'a Problem, chunk: usize) -> Vec<C32> {
    let s = CpuSpace::<'a>::new(2, 1);
    let mut a = sense(&s, p);
    let n = a.image_len();
    let (mut b, mut x) = (s.vector(n).unwrap(), s.vector(n).unwrap());
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    let mut apply = |s: &CpuSpace<'a>, v: &CpuVector<'a>, out: &mut CpuVector<'a>| -> Result<()> {
        a.normal(s, v, out)
    };
    let mut c = Cg::start(&s, n, RULE, &mut apply, &b, (&x, true)).unwrap();
    while c.advance(&s, chunk, &mut apply, &mut x).unwrap() {}
    x.get().to_vec()
}

#[test]
fn cg_in_pieces_has_the_bits_of_one_run() {
    let p = Problem::new((2, 3, 1), (16, 12));
    assert!(cg(&p, 23) == cg(&p, 1) && cg(&p, 23) == cg(&p, 7));
}

/// A restarted solve is the solve started afresh, whatever state the last one left.
#[test]
fn a_restarted_cg_has_the_bits_of_a_new_one() {
    restarted(&Problem::new((2, 3, 1), (16, 12)));
}

fn restarted<'a>(p: &'a Problem) {
    let s = CpuSpace::<'a>::new(2, 1);
    let mut a = sense(&s, p);
    let n = a.image_len();
    let (mut b, mut x) = (s.vector(n).unwrap(), s.vector(n).unwrap());
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    let mut apply = |s: &CpuSpace<'a>, v: &CpuVector<'a>, out: &mut CpuVector<'a>| -> Result<()> {
        a.normal(s, v, out)
    };
    let rule = Rule { tol: 0.1, ..RULE };
    let mut c = Cg::start(&s, n, rule, &mut apply, &b, (&x, true)).unwrap();
    c.advance(&s, 23, &mut apply, &mut x).unwrap();
    let want = (x.get().to_vec(), c.gate.size2.get(), c.gate.status.get());
    assert_ne!(want.2, [0.0, 0.0], "the first solve must end with statuses");
    s.zero(&mut x).unwrap();
    c.restart(&s, &mut apply, &b, (&x, true)).unwrap();
    c.advance(&s, 23, &mut apply, &mut x).unwrap();
    assert_eq!(
        (x.get().to_vec(), c.gate.size2.get(), c.gate.status.get()),
        want
    );
}

/// The updated residual is that of the held `x` for the new right side, without an application.
#[test]
fn a_retargeted_cg_is_the_restarted_one_to_rounding() {
    retargeted(&Problem::new((2, 3, 1), (16, 12)));
}

fn retargeted<'a>(p: &'a Problem) {
    let s = CpuSpace::<'a>::new(2, 1);
    let mut a = sense(&s, p);
    let n = a.image_len();
    let (mut b, mut b2, mut x) = (
        s.vector(n).unwrap(),
        s.vector(n).unwrap(),
        s.vector(n).unwrap(),
    );
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    s.copy(&b, &mut b2).unwrap();
    let count = std::cell::Cell::new(0);
    let mut apply = |s: &CpuSpace<'a>, v: &CpuVector<'a>, out: &mut CpuVector<'a>| -> Result<()> {
        count.set(count.get() + 1);
        a.normal(s, v, out)?;
        s.axpby(num(0.1), v, num(1.0), out)
    };
    let mut c = Cg::idle(&s, n, Rule::inner(4)).unwrap();
    c.restart(&s, &mut apply, &b, (&x, true)).unwrap();
    c.advance(&s, 4, &mut apply, &mut x).unwrap();
    s.axpby(num(0.3), &x, num(1.0), &mut b2).unwrap();
    let start = x.get().to_vec();
    let mut ends = Vec::new();
    for fresh in [false, true] {
        x = CpuVector::Own(start.clone());
        count.set(0);
        if fresh {
            c.restart(&s, &mut apply, &b2, (&x, false)).unwrap();
        } else {
            c.retarget(&s, &b2).unwrap();
        }
        let left = c.gate.size2.get();
        assert_eq!(count.get(), usize::from(fresh));
        c.advance(&s, 4, &mut apply, &mut x).unwrap();
        ends.push((left, x.get().to_vec()));
    }
    for e in 0..2 {
        assert!((ends[0].0[e] / ends[1].0[e] - 1.0).abs() < 1e-5);
    }
    let size = |v: &[C32]| v.iter().map(|z| z.norm_sqr()).sum::<f32>().sqrt();
    let apart: Vec<C32> = (ends[0].1.iter().zip(&ends[1].1))
        .map(|(a, b)| a - b)
        .collect();
    assert!(size(&apart) < 1e-5 * size(&ends[1].1));
}

/// Without a call of its own: the end of `advance` leaves the residual of `x`, so no claim of the
/// last round is left open. An inner solve with `tol = 0` saves that application.
#[test]
fn cg_settles_at_its_end_and_an_inner_solve_without_a_tolerance_does_not() {
    settled(&Problem::new((1, 3, 1), (16, 12)));
}

fn settled<'a>(p: &'a Problem) {
    let s = CpuSpace::<'a>::new(1, 1);
    let mut a = sense(&s, p);
    let n = a.image_len();
    let (mut b, mut x) = (s.vector(n).unwrap(), s.vector(n).unwrap());
    a.rhs(&s, &CpuVector::In(&p.y), &mut b).unwrap();
    let count = std::cell::Cell::new(0);
    let mut apply = |s: &CpuSpace<'a>, v: &CpuVector<'a>, out: &mut CpuVector<'a>| -> Result<()> {
        count.set(count.get() + 1);
        a.normal(s, v, out)
    };
    let rule = Rule {
        max_iter: 3,
        tol: 0.0,
        ..RULE
    };
    let mut c = Cg::start(&s, n, rule, &mut apply, &b, (&x, true)).unwrap();
    while c.advance(&s, 1, &mut apply, &mut x).unwrap() {}
    assert!(!c.advance(&s, 1, &mut apply, &mut x).unwrap());
    assert_eq!(count.replace(0), 4, "three steps and one settlement");
    c.restart(&s, &mut apply, &b, (&x, false)).unwrap();
    c.advance(&s, 3, &mut apply, &mut x).unwrap();
    assert_eq!(count.get(), 4, "the start and three steps");
}
