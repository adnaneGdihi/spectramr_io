use super::identity::{Record, Source};
use super::partition::{Partition, Spec, partition};

fn recs(files: &[&str]) -> Vec<Record> {
    files
        .iter()
        .map(|f| {
            let mut r = Record::default();
            r.files[3] = Some(f.to_string());
            r
        })
        .collect()
}

fn spec(val: f64, test: f64, group: bool, seed: u64) -> Spec {
    Spec {
        val_fraction: val,
        test_fraction: test,
        group_by_identity: group,
        seed,
    }
}

fn names(n: usize) -> Vec<String> {
    (0..n).map(|i| format!("f{i}.h5")).collect()
}

fn run(n: usize, s: Spec) -> Partition {
    let names = names(n);
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    partition(&recs(&refs), &s).unwrap()
}

fn sorted_union(p: &Partition) -> Vec<usize> {
    let mut all: Vec<usize> = [&p.train, &p.val, &p.test]
        .into_iter()
        .flatten()
        .copied()
        .collect();
    all.sort_unstable();
    all
}

#[test]
fn sides_are_disjoint_cover_everything_and_ascend() {
    let p = run(20, spec(0.2, 0.1, false, 42));
    assert_eq!((p.train.len(), p.val.len(), p.test.len()), (14, 4, 2));
    assert_eq!(sorted_union(&p), (0..20).collect::<Vec<_>>());
    for side in [&p.train, &p.val, &p.test] {
        assert!(side.windows(2).all(|w| w[0] < w[1]));
    }
}

#[test]
fn rounding_is_pythons_ties_to_even() {
    // round(2.5) == 2, round(0.5) == 0 -> max(1, 0) == 1, round(3.5) == 4.
    assert_eq!(run(5, spec(0.5, 0.0, false, 1)).val.len(), 2);
    assert_eq!(run(5, spec(0.1, 0.0, false, 1)).val.len(), 1);
    assert_eq!(run(7, spec(0.5, 0.0, false, 1)).val.len(), 4);
}

#[test]
fn a_fraction_of_zero_is_train_only_and_a_single_record_with_a_fraction_raises() {
    let p = run(6, spec(0.0, 0.0, false, 3));
    assert_eq!((p.train.len(), p.val.len(), p.test.len()), (6, 0, 0));
    assert!(partition(&recs(&["a"]), &spec(0.2, 0.0, false, 3)).is_err());
    assert!(partition(&recs(&["a"]), &spec(0.0, 0.0, false, 3)).is_ok());
    assert!(partition(&[], &spec(0.2, 0.2, true, 3)).is_ok());
}

#[test]
fn a_test_set_needs_enough_records_and_fractions_must_be_finite() {
    assert!(partition(&recs(&["a", "b"]), &spec(0.5, 0.5, false, 3)).is_err());
    assert!(partition(&recs(&["a", "b"]), &spec(0.0, 0.5, false, 3)).is_ok());
    assert!(partition(&recs(&["a", "b"]), &spec(f64::NAN, 0.0, false, 3)).is_err());
    assert!(partition(&recs(&["a", "b"]), &spec(0.1, f64::INFINITY, false, 3)).is_err());
}

#[test]
fn the_seed_decides_and_is_reproducible() {
    let a = run(40, spec(0.25, 0.0, false, 42));
    assert_eq!(a, run(40, spec(0.25, 0.0, false, 42)));
    assert_ne!(a.val, run(40, spec(0.25, 0.0, false, 43)).val);
}

#[test]
fn grouping_keeps_a_patient_on_one_side_and_ungrouped_does_not() {
    let files: Vec<String> = (0..12)
        .flat_map(|p| (1..=3).map(move |k| format!("20220610{p:02}_T1{k:02}.h5")))
        .collect();
    let refs: Vec<&str> = files.iter().map(String::as_str).collect();
    let rs = recs(&refs);
    let p = partition(&rs, &spec(0.25, 0.25, true, 5)).unwrap();
    assert!(p.identity_sources.iter().all(|s| *s == Source::M4rawName));
    let side_of = |i: usize| {
        [&p.train, &p.val, &p.test]
            .iter()
            .position(|s| s.contains(&i))
    };
    for patient in 0..12 {
        let sides: Vec<_> = (0..3).map(|k| side_of(patient * 3 + k)).collect();
        assert!(sides.iter().all(|s| *s == sides[0]), "patient {patient}");
    }
    assert_eq!((p.val.len(), p.test.len()), (6, 9));
    let flat = partition(&rs, &spec(0.25, 0.25, false, 5)).unwrap();
    assert!(flat.identity_sources.is_empty());
}

#[test]
fn a_record_without_identity_raises_only_when_grouped() {
    let rs = vec![Record::default(), Record::default(), Record::default()];
    assert!(partition(&rs, &spec(0.3, 0.0, true, 1)).is_err());
    assert!(partition(&rs, &spec(0.3, 0.0, false, 1)).is_ok());
}
