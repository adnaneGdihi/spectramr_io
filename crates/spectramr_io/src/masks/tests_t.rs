//! The schedule against hand-computed owner formulas, the family resolved along it, nesting of
//! one draw across timesteps, and planted violations that each check must see.

use super::super::core::error::Error;
use super::super::rng::Stream;
use super::family::{Draws, Family};
use super::rules::budget;
use super::schedule::Schedule;
use super::timestep::Scheduled;

pub(super) const T: usize = 10;
pub(super) const HW: (usize, usize) = (33, 40);

pub(super) fn ladder(kind: &str) -> Schedule {
    Schedule::new(kind, T, 1.0, 8.0, 2.0, None, None).unwrap()
}

pub(super) fn sched(family: Family, kind: &str) -> Scheduled {
    Scheduled {
        family,
        schedule: ladder(kind),
    }
}

pub(super) fn nested_family() -> Family {
    Family::Nested {
        core_fraction: 0.03,
        fraction: 1.0,
    }
}

pub(super) fn cascade(s: &Scheduled, seed: u64, index: u64, nested: Option<f64>) -> Vec<u8> {
    let mut out = vec![0u8; T * HW.0 * HW.1];
    s.cascade_into(
        HW,
        &Stream::from_owner_seed(seed),
        index,
        nested,
        &mut out,
        3,
    )
    .unwrap();
    out
}

pub(super) fn counts(c: &[u8]) -> Vec<usize> {
    c.chunks(HW.0 * HW.1)
        .map(|m| m.iter().filter(|&&v| v != 0).count())
        .collect()
}

/// `M_{t+1} subset-of M_t` for every consecutive pair.
pub(super) fn is_nested(c: &[u8]) -> bool {
    let p = HW.0 * HW.1;
    (1..c.len() / p).all(|t| {
        c[t * p..(t + 1) * p]
            .iter()
            .zip(&c[(t - 1) * p..t * p])
            .all(|(&now, &before)| now <= before)
    })
}

pub(super) fn non_increasing(n: &[usize]) -> bool {
    n.windows(2).all(|w| w[1] <= w[0])
}

#[test]
fn the_ladders_are_the_owners_float64_formulas() {
    let ratio = |t: f64| t / 9.0;
    for t in 0..T as i64 {
        let r = ratio(t as f64);
        let span = 7.0;
        let lin = ladder("linear").factor(t).unwrap();
        assert_eq!(lin, 1.0 + r * span);
        assert_eq!(
            ladder("power_law").factor(t).unwrap(),
            1.0 + r.powf(2.0) * span
        );
        assert_eq!(
            ladder("polynomial").factor(t).unwrap(),
            1.0 + r.powf(2.0) * span
        );
        let e = ((r * 5.0).exp() - 1.0) / (5f64.exp() - 1.0);
        assert_eq!(ladder("exponential").factor(t).unwrap(), 1.0 + e * span);
        assert_eq!(ladder("linear").fraction(t).unwrap(), 1.0 / lin.max(1.0));
    }
    let end = ladder("linear");
    assert_eq!((end.factor(0).unwrap(), end.factor(9).unwrap()), (1.0, 8.0));
}

#[test]
fn the_step_ladder_reads_a_declared_range_or_falls_back_to_base_and_max() {
    let ranged = |r: Vec<f64>| Schedule::new("step", 10, 2.0, 8.0, 2.0, Some(r), None).unwrap();
    let s = ranged(vec![2.0, 4.0, 8.0]);
    let got: Vec<f64> = (0..10).map(|t| s.factor(t).unwrap()).collect();
    // int(t / 9 * 3), clamped to the last rung at t = T - 1.
    assert_eq!(got, [2.0, 2.0, 2.0, 4.0, 4.0, 4.0, 8.0, 8.0, 8.0, 8.0]);
    let none = Schedule::new("step", 10, 2.0, 8.0, 2.0, None, None).unwrap();
    let got: Vec<f64> = (0..10).map(|t| none.factor(t).unwrap()).collect();
    assert_eq!(got, [2.0, 2.0, 2.0, 2.0, 2.0, 8.0, 8.0, 8.0, 8.0, 8.0]);
    // An empty declared range is no declaration.
    assert_eq!(ranged(vec![]).factor(9).unwrap(), 8.0);
}

#[test]
fn a_bad_schedule_or_timestep_raises() {
    let msg = |e: Error| e.to_string();
    let e = Schedule::new("cosine", 10, 1.0, 8.0, 2.0, None, None).unwrap_err();
    assert!(msg(e).contains("Supported: exponential, linear, polynomial, power_law, step"));
    assert!(Schedule::new("linear", 0, 1.0, 8.0, 2.0, None, None).is_err());
    // A floor wider than the tightest budget cannot be honoured.
    assert!(Schedule::new("linear", 10, 1.0, 8.0, 2.0, None, Some(0.2)).is_err());
    let s = ladder("linear");
    for t in [-1, T as i64, i64::MAX] {
        assert!(s.factor(t).is_err() && s.fraction(t).is_err() && s.center(t, 0.08).is_err());
    }
    // A one-step horizon sits at the top of its ladder.
    let one = Schedule::new("linear", 1, 1.0, 8.0, 2.0, None, None).unwrap();
    assert_eq!(one.factor(0).unwrap(), 8.0);
}

#[test]
fn the_acs_shrinks_toward_its_floor_with_the_power_applied_twice() {
    let s = Schedule::new("power_law", T, 1.0, 16.0, 2.0, None, Some(0.02)).unwrap();
    let nominal = 0.08;
    for t in 0..T as i64 {
        let p = (t as f64 / 9.0).powf(2.0);
        assert_eq!(
            s.center(t, nominal).unwrap(),
            nominal - p.powf(2.0) * (nominal - 0.02)
        );
    }
    // No floor, or a floor at or above the nominal width: unchanged.
    assert_eq!(ladder("linear").center(9, nominal).unwrap(), nominal);
    let wide = Schedule::new("linear", T, 1.0, 16.0, 2.0, None, Some(0.0625)).unwrap();
    assert_eq!(wide.center(9, 0.05).unwrap(), 0.05);
}

#[test]
fn the_family_follows_the_schedule_and_keeps_its_fixed_parameters() {
    let s = Scheduled {
        family: Family::VdCartesian1d {
            rows: true,
            center_fraction: 0.08,
            current_center_fraction: 0.0,
            fraction: 1.0,
            density_power: 2.0,
        },
        schedule: Schedule::new("linear", T, 1.0, 16.0, 2.0, None, Some(0.04)).unwrap(),
    };
    let Family::VdCartesian1d {
        center_fraction,
        current_center_fraction,
        fraction,
        density_power,
        ..
    } = s.at(9).unwrap()
    else {
        unreachable!()
    };
    assert_eq!(
        (center_fraction, density_power, fraction),
        (0.08, 2.0, 1.0 / 16.0)
    );
    assert_eq!(current_center_fraction, 0.08 - 1.0 * (0.08 - 0.04));
    // A fixed acquisition has no ladder, but its timestep is still checked.
    let pf = sched(
        Family::PartialFourier {
            rows: true,
            pf_fraction: 0.75,
            center_fraction: 0.03,
        },
        "linear",
    );
    assert_eq!(pf.at(4).unwrap(), pf.family);
    assert!(pf.at(T as i64).is_err());
}

#[test]
fn a_nested_family_keeps_its_budget_at_every_rung_and_nests() {
    let s = sched(nested_family(), "linear");
    let c = cascade(&s, 5, 0, None);
    let want: Vec<usize> = (0..T as i64)
        .map(|t| budget(HW.0 * HW.1, s.schedule.fraction(t).unwrap()))
        .collect();
    assert_eq!(counts(&c), want);
    assert!(is_nested(&c) && non_increasing(&counts(&c)));
    // The draw is a function of (seed, index): the same call is the same cascade.
    assert_eq!(c, cascade(&s, 5, 0, None));
    assert_ne!(c, cascade(&s, 5, 1, None));
    assert_ne!(c, cascade(&s, 6, 0, None));
}

/// A family whose permutation changes length with the shrinking ACS: its raw rungs re-draw.
fn shrinking_acs() -> Scheduled {
    Scheduled {
        family: Family::UniformCartesian {
            rows: false,
            center_fraction: 0.1,
            fraction: 1.0,
        },
        schedule: Schedule::new("linear", T, 1.0, 16.0, 2.0, None, Some(0.02)).unwrap(),
    }
}

#[test]
fn enforcing_nesting_is_the_running_intersection_of_the_raw_rungs() {
    let s = shrinking_acs();
    let raw = cascade(&s, 2, 0, None);
    assert!(
        !is_nested(&raw),
        "the draw must depend on the rung for this to test anything"
    );
    let mut out = vec![0u8; raw.len()];
    s.cascade_into(HW, &Stream::from_owner_seed(2), 0, Some(1e-6), &mut out, 3)
        .unwrap();
    assert!(is_nested(&out));
    let p = HW.0 * HW.1;
    let mut acc = vec![1u8; p];
    for (t, m) in raw.chunks(p).enumerate() {
        acc.iter_mut().zip(m).for_each(|(a, &v)| *a &= v);
        assert_eq!(&out[t * p..(t + 1) * p], &acc[..], "rung {t}");
    }
    // A family that already nests is untouched, even at the strict tolerance 1.0.
    let n = sched(nested_family(), "linear");
    assert_eq!(cascade(&n, 5, 0, None), cascade(&n, 5, 0, Some(1.0)));
}

#[test]
fn enforcement_raises_when_a_redrawing_family_collapses() {
    let mut out = vec![0u8; T * HW.0 * HW.1];
    let e = shrinking_acs()
        .cascade_into(HW, &Stream::from_owner_seed(2), 0, Some(1.0), &mut out, 2)
        .unwrap_err()
        .to_string();
    assert!(e.contains("collapsed") && e.contains("t="), "{e}");
}

#[test]
fn a_batch_item_is_the_family_at_its_own_timestep_and_draw() {
    let s = sched(nested_family(), "exponential");
    let st = Stream::from_owner_seed(9);
    let (steps, idx) = ([9i64, 0, 4, 4, 7], [3u64, 3, 8, 8, 1]);
    let p = HW.0 * HW.1;
    let mut batch = vec![0u8; 5 * p];
    s.batch_into(HW, &st, &steps, &idx, &[], &mut batch, 4)
        .unwrap();
    for (b, m) in batch.chunks(p).enumerate() {
        let f = s.at(steps[b]).unwrap();
        let mut one = vec![0u8; p];
        f.mask_into(
            HW.0,
            HW.1,
            &f.draw(HW.0, HW.1, &st, idx[b]).unwrap(),
            &mut one,
        )
        .unwrap();
        assert_eq!(m, one, "item {b}");
    }
    // Equal (t, index) items are equal and the thread count changes nothing.
    assert_eq!(batch[2 * p..3 * p], batch[3 * p..4 * p]);
    let mut one_thread = vec![0u8; 5 * p];
    s.batch_into(HW, &st, &steps, &idx, &[], &mut one_thread, 1)
        .unwrap();
    assert_eq!(batch, one_thread);
    // One draw, rising timestep: nested and shrinking (the dynamic path at a fixed pattern).
    let mut rungs = vec![0u8; T * p];
    let all: Vec<i64> = (0..T as i64).collect();
    s.batch_into(HW, &st, &all, &[3; T], &[], &mut rungs, 2)
        .unwrap();
    assert!(is_nested(&rungs) && non_increasing(&counts(&rungs)));
}

#[test]
fn injected_draws_replace_the_stream_and_are_checked() {
    let s = sched(nested_family(), "linear");
    let st = Stream::from_owner_seed(0);
    let p = HW.0 * HW.1;
    let d = Draws {
        perm: (0..p as i64).rev().collect(),
        ..Draws::default()
    };
    let mut a = vec![0u8; 2 * p];
    s.batch_into(
        HW,
        &st,
        &[3, 6],
        &[0, 0],
        std::slice::from_ref(&d),
        &mut a,
        1,
    )
    .unwrap();
    let mut b = vec![0u8; 2 * p];
    s.batch_into(HW, &st, &[3, 6], &[0, 0], &[d.clone(), d], &mut b, 2)
        .unwrap();
    assert_eq!(a, b);
    assert!(is_nested(&a) && counts(&a)[1] < counts(&a)[0]);
    let mut o = vec![0u8; 2 * p];
    let bad = [Draws::default(), Draws::default(), Draws::default()];
    assert!(
        s.batch_into(HW, &st, &[3, 6], &[0, 0], &bad, &mut o, 1)
            .is_err()
    );
}

#[test]
fn a_batch_refuses_what_does_not_fit() {
    let s = sched(nested_family(), "linear");
    let st = Stream::from_owner_seed(0);
    let p = HW.0 * HW.1;
    let mut o = vec![0u8; 2 * p];
    assert!(
        s.batch_into(HW, &st, &[1, T as i64], &[0, 0], &[], &mut o, 1)
            .is_err()
    );
    assert!(
        s.batch_into(HW, &st, &[1, -1], &[0, 0], &[], &mut o, 1)
            .is_err()
    );
    assert!(
        s.batch_into(HW, &st, &[1, 2], &[0], &[], &mut o, 1)
            .is_err()
    );
    assert!(s.batch_into(HW, &st, &[1], &[0], &[], &mut o, 1).is_err());
    let mut short = vec![0u8; T * p - 1];
    assert!(s.cascade_into(HW, &st, 0, None, &mut short, 1).is_err());
}
