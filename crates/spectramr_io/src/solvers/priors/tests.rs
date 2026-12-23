//! The lane's operations and rules against their definition.

use crate::core::meta::Meta;
use crate::solvers::dynamic::{Ops as _, Smooth, packed};
use crate::solvers::methods::Stat;
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::CpuSpace;
use crate::solvers::splitting::{Group, Ops as _};
use crate::solvers::tests::{Problem, draw, off};

const PLANE: (usize, usize) = (6, 5);

fn at(e: usize) -> (usize, usize, usize) {
    (e / 30, e / 5 % 6, e % 5)
}

#[test]
fn a_roll_moves_every_plane_round_and_back() {
    let s = CpuSpace::new(2, 2);
    let (mut x, mut y, mut z) = (
        s.vector(60).unwrap(),
        s.vector(60).unwrap(),
        s.vector(60).unwrap(),
    );
    x.get_mut().unwrap().copy_from_slice(&draw(1, 120));
    s.roll(PLANE, (4, 3), &x, &mut y).unwrap();
    for (e, v) in x.get().iter().enumerate() {
        let (p, r, c) = at(e);
        assert_eq!(y.get()[p * 30 + (r + 4) % 6 * 5 + (c + 3) % 5], *v, "{e}");
    }
    s.roll(PLANE, (2, 2), &y, &mut z).unwrap();
    assert_eq!(z.get(), x.get());
}

#[test]
fn smooth_powers_are_those_of_the_smoothed_magnitude_outside_the_corner() {
    // An odd number of elements per item, an own eps for each and one of 0 at a zero element.
    let (n, plane) = (15, (3, 5));
    let s = CpuSpace::new(2, 2);
    let mut x = s.vector(n).unwrap();
    x.get_mut().unwrap().copy_from_slice(&draw(2, 30));
    x.get_mut().unwrap()[n + 14] = C32::default();
    let eps = s.scalars(0.3).unwrap();
    eps.put(1, 0.0);
    for (kind, p) in [(Smooth::Weight, -0.5), (Smooth::Root, 0.25)] {
        let mut w = s.vector(packed(n)).unwrap();
        (s.smooth_power(kind, &eps, plane, (2, 3), &x, &mut w)).unwrap();
        for (e, v) in x.get().iter().enumerate() {
            let (i, k) = (e / n, e % n);
            let r = f64::from(v.re).powi(2) + f64::from(v.im).powi(2) + eps.at(i);
            let free = k / 5 < 2 && k % 5 < 3;
            let want = if free || r == 0.0 {
                0.0
            } else {
                r.powf(p) as f32
            };
            let c = w.get()[packed(n) * i + k / 2];
            let got = if k % 2 == 0 { c.re } else { c.im };
            assert!(
                (got - want).abs() <= 1e-6 * want,
                "{kind:?} {e}: {got} {want}"
            );
        }
    }
}

#[test]
fn a_hard_threshold_keeps_what_the_count_counts() {
    let s = CpuSpace::new(2, 1);
    let mut x = s.vector(30).unwrap();
    x.get_mut().unwrap().copy_from_slice(&draw(3, 60));
    let given = x.get().to_vec();
    let mut count = s.vector(30).unwrap();
    s.copy(&x, &mut count).unwrap();
    let r = s.scalars(1.0).unwrap();
    r.put(1, 0.5);
    let r = crate::solvers::space::per(&r);
    s.group(r, 1, Group::Hard, PLANE, (1, 2), &mut x).unwrap();
    (s.group(r, 1, Group::Count, PLANE, (1, 2), &mut count)).unwrap();
    for (e, v) in given.iter().enumerate() {
        let limit = if e < 30 { 1.0 } else { 0.5 };
        let (_, row, col) = at(e);
        let free = row < 1 && col < 2;
        let keep = v.norm() > limit;
        let want = if free || keep { *v } else { C32::default() };
        assert_eq!(x.get()[e], want, "{e}");
        let one = C32::new(f32::from(u8::from(keep)), 0.0);
        assert_eq!(count.get()[e], if free { *v } else { one }, "{e}");
    }
}

/// `mu` and the shifts change nothing at their defaults, `mu` shrinks and `seed` decides the shifts.
#[test]
fn the_options_of_l1_wavelet_act_only_when_asked() {
    let p = Problem::new((2, 3, 1), (16, 16));
    let run = |more: &[(&'static str, Meta)]| {
        let mut o = vec![("lam", Meta::Float(0.05)), ("max_iter", Meta::Int(12))];
        o.push(("tol", Meta::Float(0.0)));
        o.extend(more.iter().cloned());
        p.solve("l1_wavelet", &o, 2).unwrap()
    };
    let random = |seed| {
        [
            ("shift", Meta::Str("random".into())),
            ("seed", Meta::Int(seed)),
        ]
    };
    let (plain, _) = run(&[]);
    assert_eq!(
        plain,
        run(&[("mu", Meta::Float(0.0)), ("seed", Meta::Int(3))]).0
    );
    let (net, _) = run(&[("mu", Meta::Float(0.5))]);
    assert!(crate::solvers::tests::norm(&net) < 0.95 * crate::solvers::tests::norm(&plain));
    let (one, two) = (run(&random(1)).0, run(&random(2)).0);
    assert_eq!(one, run(&random(1)).0);
    assert!(off(&one, &two) > 1e-3 && off(&one, &plain) > 1e-3);
    let refused = p.solve(
        "l1_wavelet",
        &[("lam", Meta::Float(0.1)), random(0)[0].clone()],
        1,
    );
    assert!(refused.unwrap_err().to_string().contains("requires seed"));
}

/// The objective of `iht` does not rise: more iterations never end higher.
#[test]
fn iht_descends() {
    let p = Problem::new((1, 3, 1), (16, 16));
    let mut last = f64::INFINITY;
    for k in [1, 2, 4, 8, 16, 32] {
        let o = [
            ("lam", Meta::Float(0.2)),
            ("max_iter", Meta::Int(k)),
            ("tol", Meta::Float(0.0)),
        ];
        let (_, r) = p.solve("iht", &o, 1).unwrap();
        let j = r[Stat::Objective as usize];
        assert!(j <= last * (1.0 + 1e-6), "{k}: {j} after {last}");
        last = j;
    }
}
