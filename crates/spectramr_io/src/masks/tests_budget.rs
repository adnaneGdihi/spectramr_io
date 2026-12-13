use super::budget::*;

/// A nested 4-rung cascade over 8 lines: rung 0 keeps all, then 6, 4, 2 (centre line 4).
const CASCADE: [u8; 32] = [
    1, 1, 1, 1, 1, 1, 1, 1, //
    0, 1, 1, 1, 1, 1, 1, 0, //
    0, 0, 1, 1, 1, 1, 0, 0, //
    0, 0, 0, 1, 1, 0, 0, 0,
];

#[test]
fn ranking_is_first_drop_then_distance_and_core_is_the_top_run() {
    let r = rank_lines(&CASCADE, 4, 8, true).unwrap();
    assert_eq!(r.kept, [8, 6, 4, 2]);
    // Line 4 is the centre; the equidistant 3 and 5 tie and fall to the lower index.
    assert_eq!(r.order, [4, 3, 5, 2, 6, 1, 7, 0]);
    assert_eq!(r.core, [0, 0, 0, 1, 1, 0, 0, 0]);
}

#[test]
fn budget_rounds_half_even_and_lifts_distinct_rungs() {
    // round(8 * 5 / 8) = 5; round(6 * 5 / 8) = round(3.75) = 4; 4 * 5 / 8 = 2.5 -> 2; 2 * 5 / 8 = 1.25 -> 1
    let plain = acquired_budget(&[8, 6, 4, 2], &[5], 8, false).unwrap();
    assert_eq!(plain, [5, 4, 2, 1]);
    // Two rungs sharing a rounded count are pulled apart only under `strict`.
    assert_eq!(acquired_budget(&[8, 7], &[1], 8, false).unwrap(), [1, 1]);
    assert_eq!(acquired_budget(&[8, 7], &[1], 8, true).unwrap(), [2, 1]);
}

#[test]
fn budget_lines_keeps_the_best_acquired_lines_only() {
    let r = rank_lines(&CASCADE, 4, 8, true).unwrap();
    let acquired = [0u8, 1, 1, 1, 1, 1, 1, 0];
    let mut out = [0u8; 8];
    budget_lines(&r, &[3], &acquired, &mut out).unwrap();
    assert_eq!(out, [0, 0, 0, 1, 1, 0, 0, 0]);
    assert!(budget_lines(&r, &[4], &acquired, &mut out).is_err());
}

#[test]
fn a_wrong_drop_order_changes_the_ranking() {
    // Planted: a cascade whose outer lines survive longer must outrank the nearer ones.
    let mut c = CASCADE;
    c[24..].copy_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
    c[16..24].copy_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
    c[8..16].copy_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0]);
    let r = rank_lines(&c, 4, 8, true).unwrap();
    assert_eq!(r.order[0], 0);
    assert_ne!(r.order, rank_lines(&CASCADE, 4, 8, true).unwrap().order);
}

#[test]
fn dynamic_lines_rank_core_then_draw_then_shuffle() {
    let (draws, acquired) = ([0u8, 1, 0, 0], [1u8, 1, 1, 1]);
    let (core, shuffle) = ([0u8, 0, 0, 1], [3i64, 0, 2, 1]);
    let mut out = [0u8; 4];
    dynamic_lines(&draws, &acquired, &core, &shuffle, &[2], &mut out).unwrap();
    assert_eq!(out, [0, 1, 0, 1]);
}

#[test]
fn core_defect_names_the_failing_budget() {
    assert!(
        core_budget_defect(2, &[8, 4], 8, 8, false)
            .unwrap()
            .is_none()
    );
    let msg = core_budget_defect(6, &[8, 4], 8, 8, false)
        .unwrap()
        .unwrap();
    assert!(msg.contains("cannot hold the 6-line ACS core"), "{msg}");
}
