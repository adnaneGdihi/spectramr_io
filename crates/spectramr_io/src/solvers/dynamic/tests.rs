//! The lane's operations against their definition.

use super::along::{Along, Components};
use super::{Ops, packed};
use crate::solvers::space::{C32, Grid, Space, num};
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

/// Series whose pixel `r` follows the Fourier mode `f_r` alone, with the energy `a_r^2`: the modes
/// are the components, in the order of their energies, which is another one in each item.
#[test]
fn the_components_are_those_a_series_is_made_of() {
    let (e, hw) = (4, 3);
    let of = [
        [(1, 3.0), (3, 2.0), (0, 1.0)],
        [(2, 0.5e6), (0, 1e6), (1, 2e6)],
    ];
    let g = Grid {
        items: 2,
        frames: e,
        h: 1,
        w: hw,
    };
    let s = CpuSpace::new(2, 2);
    let mode = |f: usize, t: usize| {
        let turn = std::f64::consts::TAU * (f * t) as f64 / e as f64;
        C32::new(0.5 * turn.cos() as f32, 0.5 * turn.sin() as f32)
    };
    let mut x = s.vector(e * hw).unwrap();
    for (at, v) in x.get_mut().unwrap().iter_mut().enumerate() {
        let (f, a) = of[at / (e * hw)][at % hw];
        *v = mode(f, at % (e * hw) / hw) * C32::new(0.0, a);
    }
    for k in 1..=e {
        let p = Along::Components(Components::of(&s, &x, g, k).unwrap());
        assert_eq!(p.len(), k * hw);
        let (mut c, mut back) = (s.vector(k * hw).unwrap(), s.vector(e * hw).unwrap());
        p.analyse(&s, &x, &mut c).unwrap();
        p.synthesise(&s, &c, &mut back).unwrap();
        for (i, series) in of.iter().enumerate() {
            let mut order: Vec<usize> = (0..hw).collect();
            order.sort_by(|&p, &q| series[q].1.total_cmp(&series[p].1));
            let top = series[order[0]].1;
            for (r, &(_, size)) in series.iter().enumerate() {
                let rank = order.iter().position(|&q| q == r).unwrap();
                for j in 0..k {
                    let want = if j == rank { size } else { 0.0 };
                    let got = c.get()[(i * k + j) * hw + r].norm();
                    assert!((got - want).abs() < 1e-6 * top, "{k} {i} {r} {j}: {got}");
                }
                for t in 0..e {
                    let at = (i * e + t) * hw + r;
                    let want = if rank < k {
                        x.get()[at]
                    } else {
                        C32::default()
                    };
                    assert!(
                        (back.get()[at] - want).norm() < 1e-6 * top,
                        "{k} {i} {r} {t}"
                    );
                }
            }
        }
    }
}
