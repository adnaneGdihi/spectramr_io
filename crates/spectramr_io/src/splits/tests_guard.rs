use super::digest::{records_digest, written_key};
use super::file_id::file_ids;
use super::guard::{GuardError, guard};
use super::naming::Naming;
use super::record::Rec;

fn rec(fields: &[(usize, &str)]) -> Rec {
    let mut r = Rec::default();
    for &(slot, v) in fields {
        r.vals[slot] = Some(v.to_owned());
    }
    r.file_id = r.vals[5].clone();
    r.no_file_id = r.file_id.is_none().then(|| "{}".to_owned());
    r.no_identity = r.vals.iter().all(Option::is_none).then(|| "{}".to_owned());
    r
}

const SUBJECT: usize = 0;
const FILE_ID: usize = 5;

fn sub(subject: &str, file: &str) -> Rec {
    rec(&[(SUBJECT, subject), (FILE_ID, file)])
}

fn two(train: Vec<Rec>, val: Vec<Rec>) -> Vec<(String, Vec<Rec>)> {
    vec![("train".into(), train), ("val".into(), val)]
}

// Digests frozen from `split_guard.records_digest` (tests/goldens/split_identity_golden.json).
#[test]
fn digest_matches_the_python_owner() {
    assert_eq!(
        records_digest(&[]).unwrap(),
        "4f53cda18c2baa0c0354bb5f9a3ecbe5ed12ab4d8e11ba873c2f11161202b945"
    );
    let same_key = [sub("a", "f2"), sub("a", "f1")];
    assert_eq!(
        records_digest(&same_key).unwrap(),
        "839cfa272624468c9a3650675d6e9c14ce33459c5a132e5725440ff9f4d28f60"
    );
    let unicode = [sub("\u{e9}\u{1f600}", "x"), sub("q\"\\", "y\n")];
    assert_eq!(
        records_digest(&unicode).unwrap(),
        "e860f653c1598494c5b928c40a19af962423d614abb659fd7d85a6be270242dd"
    );
    let cases = [sub("B", "f"), sub("a", "f"), sub("\u{c0}", "f")];
    assert_eq!(
        records_digest(&cases).unwrap(),
        "c2310174f7e8d46399d930758864e36ac29054f779d678a1f1fc4f861cc27d21"
    );
}

#[test]
fn a_record_without_identity_has_no_key() {
    assert!(written_key(&Rec::default()).is_err());
    assert!(records_digest(&[Rec::default()]).is_err());
}

#[test]
fn disjoint_splits_are_stamped_with_their_weakest_source() {
    let label = rec(&[(3, "d/sub-3/x.h5"), (FILE_ID, "f")]);
    let out = guard(
        &two(vec![sub("a", "f1"), label], vec![sub("z", "f2")]),
        "ds",
        Naming::default(),
    )
    .unwrap();
    assert_eq!(out[0].1.identity_source, "subject_label");
    assert_eq!((out[0].1.n_records, out[0].1.n_identities), (2, 2));
    assert_eq!(out[1].1.identity_source, "subject_field");
}

#[test]
fn a_shared_subject_is_refused_with_the_owners_message() {
    let Err(GuardError::Leak(m)) = guard(
        &two(vec![sub("Sub-1", "f1")], vec![sub(" sub-1 ", "f2")]),
        "ds",
        Naming::default(),
    ) else {
        panic!("expected a leak");
    };
    assert_eq!(
        m,
        "the 'train' and 'val' splits share 1 identities (key: subject_field); first 1: \
         ['sub-1']. Rebuild the split (its manifests, or the dataset's own split) so each \
         subject sits in one split."
    );
}

#[test]
fn a_seed_is_its_own_identity_and_is_not_normalised() {
    let seeded = |s: &str, f: &str| Rec {
        seed: Some(s.into()),
        ..rec(&[(FILE_ID, f)])
    };
    let ok = guard(
        &two(vec![seeded("A", "a")], vec![seeded("a", "b")]),
        "ds",
        Naming::default(),
    )
    .unwrap();
    assert_eq!(ok[0].1.identity_source, "synthetic");
    let leak = guard(
        &two(vec![seeded("0", "a")], vec![seeded("0", "b")]),
        "ds",
        Naming::default(),
    );
    assert!(matches!(leak, Err(GuardError::Leak(_))));
}

#[test]
fn identity_is_refused_before_a_missing_file_id() {
    let no_fid = rec(&[(SUBJECT, "a")]);
    let none = Rec {
        no_identity: Some("{}".into()),
        ..Rec::default()
    };
    let r = guard(&two(vec![no_fid], vec![none]), "ds", Naming::default());
    assert!(
        matches!(r, Err(GuardError::Identity(m)) if m.starts_with("split 'val' record 0 carries no subject"))
    );
}

#[test]
fn file_ids_name_the_first_record_without_one() {
    let m = file_ids(&[sub("a", "f"), rec(&[(SUBJECT, "b")])], "d'", "w").unwrap_err();
    assert_eq!(
        m,
        "dataset \"d'\": a volume has no file_id, which the w needs to tell volumes apart; \
         offending record: {}. Make the dataset stamp 'file_id' on every record (manifests \
         carry it; a custom index must add it)."
    );
    assert_eq!(file_ids(&[sub("a", "f")], "d", "w").unwrap(), ["f"]);
}

#[test]
fn a_shared_file_is_refused_even_when_subjects_differ() {
    let a = rec(&[(SUBJECT, "a"), (3, "p/x.h5"), (FILE_ID, "f1")]);
    let b = rec(&[(SUBJECT, "b"), (3, "p/x.h5"), (FILE_ID, "f2")]);
    let Err(GuardError::Leak(m)) = guard(&two(vec![a], vec![b]), "ds", Naming::default()) else {
        panic!()
    };
    assert!(m.contains("(key: file)"), "{m}");
}

#[test]
fn an_m4raw_dataset_refuses_a_name_that_is_no_patients() {
    let odd = || two(vec![sub("a", "scan_01")], vec![sub("b", "2022061001_PD01")]);
    let Err(GuardError::Identity(m)) = guard(&odd(), "ds", Naming::M4raw) else {
        panic!("an M4Raw dataset must refuse a record whose name is no patient's")
    };
    assert!(
        m.contains("split 'train' record 0") && m.contains("scan_01"),
        "{m}"
    );
    assert!(guard(&odd(), "ds", Naming::Release).is_ok());
}

#[test]
fn an_m4raw_dataset_keeps_a_patient_on_one_side() {
    let (a, b) = (
        rec(&[(FILE_ID, "2022061001_PD01")]),
        rec(&[(FILE_ID, "2022061001_PD02")]),
    );
    let Err(GuardError::Leak(m)) =
        guard(&two(vec![a.clone()], vec![b.clone()]), "ds", Naming::M4raw)
    else {
        panic!("two repetitions of one patient are one identity")
    };
    assert!(m.contains("m4raw_name"), "{m}");
    assert!(guard(&two(vec![a], vec![b]), "ds", Naming::Release).is_ok());
}

#[test]
fn release_naming_leaves_non_m4raw_records_as_before() {
    let out = guard(
        &two(vec![sub("A", "f1")], vec![sub("b", "f2")]),
        "ds",
        Naming::Release,
    )
    .unwrap();
    assert_eq!(out[0].1.identity_source, "subject_field");
}
