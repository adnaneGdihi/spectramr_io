//! The k-t mask keeps the centred `max(1, round(n f))` box on each axis and its sample budget.
//! The named ACS rule itself is pinned in `masks::tests`, and the mask values by `tests_flow`'s
//! owner goldens.

use super::super::kernels::math::axis::centred;
use super::kt::KtMask;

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
    // round(12 * 0.25) = 3 rows, round(9 * 0.25) = 2 columns.
    let (rows, cols) = (centred(12, 3), centred(9, 2));
    let want: Vec<bool> = (0..108)
        .map(|i| rows.contains(&(i / 9)) && cols.contains(&(i % 9)))
        .collect();
    assert_eq!(centre, want);
}
