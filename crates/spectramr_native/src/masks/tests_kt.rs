//! The k-t mask's centre box through the named ACS rule is the box the flow mask drew before it
//! moved here (`centred(n, max(1, round(n f)))`), on every grid and fraction `KtMask::plan` admits.

use super::super::kernels::math::axis::centred;
use super::kt::{KT_ACS, KtMask};
use super::rules::{AcsRule, acs_lines, py_round};
use std::ops::Range;

fn former(n: usize, f: f64) -> Range<usize> {
    centred(n, py_round(n as f64 * f).max(1) as usize)
}

fn fractions() -> impl Iterator<Item = f64> {
    (0..1000)
        .map(|i| f64::from(i) / 1000.0)
        .chain([0.0625, 0.08, 0.125, 0.5 - 1e-12])
}

#[test]
fn the_named_rule_draws_the_former_box() {
    for n in 1..=160 {
        for f in fractions() {
            assert_eq!(acs_lines(n, f, KT_ACS), former(n, f), "n={n} f={f}");
        }
    }
}

#[test]
fn another_named_rule_would_move_the_box() {
    // The pin above discriminates: placing the band from the edge differs on even n, odd k.
    let edge = AcsRule::RoundFromEdge { min: 1 };
    assert_ne!(acs_lines(8, 3.0 / 8.0, edge), former(8, 3.0 / 8.0));
}

#[test]
fn the_mask_keeps_its_centre_box_and_budget() {
    let kt = KtMask {
        grid: [12, 9],
        acceleration: 4.0,
        center_fraction: 0.25,
        sigma: 0.4,
    };
    let (budget, centre) = kt.plan().unwrap();
    assert_eq!(budget, 27);
    let (rows, cols) = (former(12, 0.25), former(9, 0.25));
    let want: Vec<bool> = (0..108)
        .map(|i| rows.contains(&(i / 9)) && cols.contains(&(i % 9)))
        .collect();
    assert_eq!(centre, want);
}
