use super::identity::intern;
use super::partition::partition;

fn sides(n: usize, groups: Option<&[&str]>, val: f64, test: f64, seed: u64) -> [Vec<usize>; 3] {
    let codes = groups.map(|g| intern(g.iter().copied()).unwrap().codes);
    let p = partition(n, codes.as_deref(), val, test, seed).unwrap();
    [p.train, p.val, p.test]
}

fn sizes(s: &[Vec<usize>; 3]) -> [usize; 3] {
    [s[0].len(), s[1].len(), s[2].len()]
}

fn is_cover(s: &[Vec<usize>; 3], n: usize) -> bool {
    let mut all: Vec<usize> = s.iter().flatten().copied().collect();
    all.sort_unstable();
    all == (0..n).collect::<Vec<_>>() && s.iter().all(|v| v.windows(2).all(|w| w[0] < w[1]))
}

#[test]
fn sizes_follow_pythons_rounding_and_clamps() {
    // (n, val, test, [train, val, test]); round(2.5) == 2, round(0.5) == 0 -> max(1, 0).
    for (n, val, test, want) in [
        (20, 0.2, 0.1, [14, 4, 2]),
        (5, 0.5, 0.0, [3, 2, 0]),
        (5, 0.1, 0.0, [4, 1, 0]),
        (7, 0.5, 0.0, [3, 4, 0]),
        (6, 0.0, 0.0, [6, 0, 0]),
        (2, 0.0, 0.5, [1, 0, 1]),
        (4, 1.5, 0.0, [1, 3, 0]),
    ] {
        let s = sides(n, None, val, test, 42);
        assert_eq!(sizes(&s), want, "n={n} val={val} test={test}");
        assert!(is_cover(&s, n));
    }
}

#[test]
fn refusals_name_the_crates_own_parameters() {
    let nan = f64::NAN;
    for (n, val, test, needle) in [
        (1, 0.2, 0.0, "val_fraction=0.2"),
        (2, 0.5, 0.5, "test_fraction=0.5"),
        (3, nan, 0.0, "val_fraction must be finite"),
        (3, 0.1, f64::INFINITY, "test_fraction must be finite"),
    ] {
        let e = partition(n, None, val, test, 1).unwrap_err().to_string();
        assert!(e.contains(needle), "{e}");
    }
    assert!(partition(1, None, 0.0, 0.0, 1).is_ok());
    assert!(partition(0, None, 0.2, 0.2, 1).is_ok());
    assert!(partition(3, Some(&[0, 1]), 0.2, 0.0, 1).is_err());
}

#[test]
fn the_seed_decides_and_is_reproducible() {
    let a = sides(40, None, 0.25, 0.0, 42);
    assert_eq!(a, sides(40, None, 0.25, 0.0, 42));
    assert_ne!(a[1], sides(40, None, 0.25, 0.0, 43)[1]);
}

#[test]
fn one_record_per_label_is_the_ungrouped_split() {
    let labels: Vec<String> = (0..30).map(|i| format!("p{i}")).collect();
    let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    assert_eq!(
        sides(30, Some(&refs), 0.2, 0.1, 7),
        sides(30, None, 0.2, 0.1, 7)
    );
}

#[test]
fn a_label_stays_on_one_side_and_counts_as_one_unit() {
    let labels: Vec<String> = (0..36).map(|i| format!("p{}", i / 3)).collect();
    let refs: Vec<&str> = labels.iter().map(String::as_str).collect();
    let s = sides(36, Some(&refs), 0.25, 0.25, 5);
    assert_eq!(sizes(&s), [3 * 7, 3 * 2, 3 * 3]);
    assert!(is_cover(&s, 36));
    for side in &s {
        assert!(side.iter().all(|&i| side.contains(&(i / 3 * 3))));
    }
}

#[test]
fn units_are_shuffled_not_records() {
    // Two labels of very different size: a record shuffle would put the big one in val far more
    // often than the small one; a unit shuffle picks each with the same chance.
    let labels: Vec<&str> = (0..11)
        .map(|i| if i < 10 { "big" } else { "small" })
        .collect();
    let mut big_val = 0;
    for seed in 0..200 {
        let s = sides(11, Some(&labels), 0.5, 0.0, seed);
        big_val += usize::from(!s[1].is_empty() && s[1][0] == 0);
    }
    assert!((60..140).contains(&big_val), "{big_val}");
}
