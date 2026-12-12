use super::few_shot::few_shot_subjects;
use super::site::{Require, SiteSplit, split_by_site};

const REQ: Require = Require {
    holdout_match: true,
    train_sites_match: true,
};

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|x| x.to_string()).collect()
}

#[test]
fn holdout_goes_to_val_and_test_site_is_dropped() {
    let sites = s(&["a", "b", "c", "a", "b"]);
    let r = split_by_site(&sites, &s(&["b"]), &[], &s(&["c"]), REQ).unwrap();
    assert_eq!(
        r,
        SiteSplit {
            train: vec![0, 3],
            val: vec![1, 4],
            test: vec![2]
        }
    );
}

#[test]
fn test_site_inside_val_follows_train_in_dropped_order() {
    let sites = s(&["a", "b", "a", "b"]);
    let r = split_by_site(&sites, &[], &s(&["a", "b"]), &s(&["b"]), REQ).unwrap();
    assert_eq!(r.test, vec![1, 3, 1, 3]);
    assert_eq!((r.train, r.val), (vec![0, 2], vec![0, 2]));
}

#[test]
fn errors_name_the_offending_site() {
    let sites = s(&["a", "b"]);
    let e = |h: &[&str], t: &[&str], x: &[&str]| {
        split_by_site(&sites, &s(h), &s(t), &s(x), REQ)
            .unwrap_err()
            .to_string()
    };
    assert!(e(&["zz"], &[], &[]).contains("zz"));
    assert!(e(&[], &["zz"], &[]).contains("zz"));
    assert!(e(&["a"], &[], &["a"]).contains("holdout_site"));
    assert!(e(&[], &["a"], &["a"]).contains("train_sites"));
    assert!(e(&[], &[], &["zz"]).contains("zz"));
    assert!(e(&["A"], &[], &[]).contains("\"A\""));
}

#[test]
fn few_shot_is_nested_and_bounded() {
    let ids = s(&["d", "a", "c", "b", "a"]);
    let one = few_shot_subjects(&ids, 1, 7).unwrap();
    let two = few_shot_subjects(&ids, 2, 7).unwrap();
    assert!(two.contains(&one[0]));
    assert!(few_shot_subjects(&ids, 0, 7).is_err());
    assert!(few_shot_subjects(&ids, 5, 7).is_err());
    assert_eq!(
        few_shot_subjects(&ids, 4, 7).unwrap(),
        s(&["a", "b", "c", "d"])
    );
}
