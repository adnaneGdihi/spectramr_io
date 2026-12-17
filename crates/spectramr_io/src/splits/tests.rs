use super::assign::{AxisCol, Lists, assign};
use super::few_shot::few_shot_subjects;
use super::identity::intern;
use super::side::Side;
use super::side::Side::{Dropped, Test, Train, Val};

fn sites(v: &[&str], val: &[&str], test: &[&str], keep: &[&str]) -> Result<Vec<Side>, String> {
    let i = intern(v.iter().copied()).unwrap();
    let ax = AxisCol {
        codes: &i.codes,
        second: None,
        names: &i.names,
    };
    assign(&ax, &Lists { val, test, keep }, true).map_err(|e| e.to_string())
}

#[test]
fn held_goes_to_val_test_to_test_and_the_rest_trains() {
    let got = sites(&["a", "b", "c", "a", "b"], &["b"], &["c"], &[]).unwrap();
    assert_eq!(got, [Train, Val, Test, Train, Val]);
}

#[test]
fn a_record_outside_train_values_joins_no_side() {
    let got = sites(&["a", "b", "c"], &["b"], &[], &["a"]).unwrap();
    assert_eq!(got, [Train, Val, Dropped]);
}

#[test]
fn errors_name_the_offending_value() {
    let e = |v: &[&str], t: &[&str], k: &[&str]| sites(&["a", "b"], v, t, k).unwrap_err();
    assert!(e(&["zz"], &[], &[]).contains("zz"));
    assert!(e(&[], &["zz"], &[]).contains("zz"));
    assert!(e(&[], &[], &["zz"]).contains("zz"));
    assert!(e(&["a"], &["a"], &[]).contains("both held out"));
    assert!(e(&[], &["a"], &["a"]).contains("train value"));
}

#[test]
fn few_shot_is_nested_and_bounded() {
    let ids = ["d", "a", "c", "b", "a"];
    let one = few_shot_subjects(&ids, 1, 7).unwrap();
    let two = few_shot_subjects(&ids, 2, 7).unwrap();
    assert!(two.contains(&one[0]));
    assert!(few_shot_subjects(&ids, 0, 7).is_err());
    assert!(few_shot_subjects(&ids, 5, 7).is_err());
    assert_eq!(few_shot_subjects(&ids, 4, 7).unwrap(), ["a", "b", "c", "d"]);
}

#[test]
fn a_pair_hitting_held_and_test_values_is_refused_and_keep_needs_every_value() {
    let i = intern(["t1", "t2", "t1", "t2"].into_iter()).unwrap();
    let second = [1u32, 0, 0, 1];
    let ax = AxisCol {
        codes: &i.codes,
        second: Some(&second),
        names: &i.names,
    };
    let lists = |val, test, keep| Lists { val, test, keep };
    let both = assign(&ax, &lists(&["t1"], &["t2"], &[]), true).unwrap_err();
    assert!(both.to_string().contains("record 0"));
    let got = assign(&ax, &lists(&["t1"], &[], &["t2"]), true).unwrap();
    assert_eq!(got, [Val, Val, Val, Train]);
}
