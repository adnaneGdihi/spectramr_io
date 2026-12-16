//! Planted violations: each shape the checks of `tests_t.rs` claim to catch, built on purpose.

use super::super::rng::Stream;
use super::rules::py_round;
use super::schedule::Schedule;
use super::tests_t::{
    HW, T, cascade, counts, is_nested, ladder, nested_family, non_increasing, sched,
};

#[test]
fn planted_a_redrawn_cascade_is_not_nested() {
    let s = sched(nested_family(), "linear");
    let st = Stream::from_owner_seed(5);
    let p = HW.0 * HW.1;
    let mut c = vec![0u8; T * p];
    let all: Vec<i64> = (0..T as i64).collect();
    let fresh: Vec<u64> = (0..T as u64).collect();
    s.batch_into(HW, &st, &all, &fresh, &[], &mut c, 2).unwrap();
    assert!(
        !is_nested(&c),
        "a new draw per timestep must break M_{{t+1}} <= M_t"
    );
}

#[test]
fn planted_a_reversed_timestep_direction_is_seen() {
    let s = sched(nested_family(), "linear");
    let p = HW.0 * HW.1;
    let c = cascade(&s, 5, 0, None);
    let reversed: Vec<u8> = c.chunks(p).rev().flatten().copied().collect();
    assert!(!is_nested(&reversed) && !non_increasing(&counts(&reversed)));
    assert!(non_increasing(&counts(&c)));
}

#[test]
fn planted_a_truncating_budget_differs_from_the_owners_rounding() {
    let s = sched(nested_family(), "linear");
    let n = counts(&cascade(&s, 5, 0, None));
    let floor: Vec<usize> = (0..T as i64)
        .map(|t| ((HW.0 * HW.1) as f64 * s.schedule.fraction(t).unwrap()) as usize)
        .collect();
    let half_up: Vec<usize> = (0..T as i64)
        .map(|t| (py_round((HW.0 * HW.1) as f64 * s.schedule.fraction(t).unwrap()).max(1)) as usize)
        .collect();
    assert_eq!(n, half_up);
    assert_ne!(
        n, floor,
        "the rounding check cannot tell truncation from round()"
    );
}

#[test]
fn planted_a_schedule_run_backwards_is_not_the_owners() {
    let up = ladder("linear");
    let down = Schedule::new("linear", T, 8.0, 1.0, 2.0, None, None).unwrap();
    // The owner clamps `max(1, max_acceleration)` and `span = max(0, max - base)`: a descending
    // ladder is a flat one at `base`, never a reversed one.
    assert!((0..T as i64).all(|t| down.factor(t).unwrap() == 8.0));
    assert_ne!(up.factor(0).unwrap(), up.factor(9).unwrap());
}
