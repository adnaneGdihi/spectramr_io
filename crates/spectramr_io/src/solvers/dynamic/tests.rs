//! The lane's operations against their definition.

use super::{Ops, packed};
use crate::solvers::space::{C32, Space, num};
use crate::solvers::space_cpu::{CpuSpace, CpuVector};

/// An odd length leaves one packed weight unused; each item has its own scale.
#[test]
fn weights_are_the_power_of_the_magnitude_and_divide_it_out() {
    let (items, n) = (2, 5);
    let s = CpuSpace::new(items, 2);
    let mut x = s.vector(n).unwrap();
    for (e, v) in x.get_mut().unwrap().iter_mut().enumerate() {
        *v = C32::new(0.3 * e as f32 - 1.0, 0.5);
    }
    x.get_mut().unwrap()[3] = C32::default();
    x.get_mut().unwrap()[7] = C32::new(1e-45, 0.0);
    let scale = s.scalars(2.0).unwrap();
    scale.put(1, 0.5);
    for p in [0.5, 0.25, 0.9] {
        let (mut w, mut q) = (s.vector(packed(n)).unwrap(), s.vector(n).unwrap());
        s.power_weights(p, &scale, &x, &mut w, &mut q).unwrap();
        let mut back = s.vector(n).unwrap();
        s.weigh_add(&w, &q, num(0.0), &q, &mut back).unwrap();
        let mut sum = s.vector(n).unwrap();
        s.weigh_add(&w, &q, num(-1.0), &x, &mut sum).unwrap();
        for (e, v) in x.get().iter().enumerate() {
            // Item 1's tiny element: its weight is 0 where the inverse would overflow.
            let want = (f64::from(v.norm()) / scale.at(e / n)).powf(p) as f32;
            let kept = want >= f32::MIN_POSITIVE;
            let (want, v) = if kept {
                (want, *v)
            } else {
                (0.0, C32::default())
            };
            let c = w.get()[packed(n) * (e / n) + e % n / 2];
            let got = if e % n % 2 == 0 { c.re } else { c.im };
            assert!((got - want).abs() <= 1e-6 * want, "{p} {e}: {got} {want}");
            assert!((back.get()[e] - v).norm() <= 3e-7 * v.norm(), "{p} {e}");
            assert!(sum.get()[e].norm() <= 3e-7 * v.norm() + 2e-45, "{p} {e}");
        }
    }
}

/// No signal has no scale, and gives weights of 0 rather than NaN.
#[test]
fn a_scale_of_zero_gives_zero_weights() {
    let s = CpuSpace::new(1, 1);
    let (x, scale) = (s.vector(3).unwrap(), s.scalars(0.0).unwrap());
    let (mut w, mut q) = (s.vector(2).unwrap(), s.vector(3).unwrap());
    s.power_weights(0.5, &scale, &x, &mut w, &mut q).unwrap();
    assert!(w.get().iter().chain(q.get()).all(|v| *v == C32::default()));
}

/// One item for all, or an own one each.
#[test]
fn a_shared_item_is_every_items() {
    let s = CpuSpace::new(3, 2);
    let mut x = s.vector(2).unwrap();
    for (e, v) in x.get_mut().unwrap().iter_mut().enumerate() {
        *v = C32::new(e as f32, 1.0);
    }
    let one = CpuVector::In(&x.get()[2..4]);
    let mut y = s.vector(2).unwrap();
    s.share(&one, &mut y).unwrap();
    assert_eq!(y.get(), one.get().repeat(3));
    s.share(&x, &mut y).unwrap();
    assert_eq!(y.get(), x.get());
}

/// Up to its item's limit, inclusive, so that a limit of 0 replaces the zeros.
#[test]
fn a_seed_replaces_what_is_within_the_limit() {
    let s = CpuSpace::new(2, 2);
    let (mut x, mut z) = (s.vector(3).unwrap(), s.vector(3).unwrap());
    z.get_mut().unwrap().fill(C32::new(7.0, 1.0));
    let (a, b, zero) = (C32::new(0.0, 0.5), C32::new(2.0, 0.0), C32::default());
    (x.get_mut().unwrap()).copy_from_slice(&[a, b, zero, a, b, zero]);
    let limit = s.scalars(0.0).unwrap();
    limit.put(1, 0.5);
    s.seed(&limit, &z, &mut x).unwrap();
    let new = C32::new(7.0, 1.0);
    assert_eq!(x.get(), &[a, b, new, new, b, new]);
}
