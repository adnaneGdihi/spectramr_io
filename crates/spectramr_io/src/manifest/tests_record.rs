//! `Record::entry`, the bridge from a manifest row to a `datasets::index::Entry`.

use super::super::datasets::index::Entry;
use super::record::Record;

fn full() -> Record {
    Record {
        id: "r1".into(),
        subject_id: "sub-01".into(),
        path: "a/x.h5".into(),
        contrast: "T1".into(),
        session: Some("ses-1".into()),
        site: Some("s".into()),
        repetition: Some("2".into()),
        slice: Some(7),
        n_slices: Some(18),
        target_path: Some("b/t.h5".into()),
        target_contrast: Some("T2".into()),
        pairing_status: Some("paired".into()),
        split_hint: Some("train".into()),
        field_strength: Some(3.0),
        coil_map_path: Some("c/m.h5".into()),
        qc: Some("ok".into()),
        size_bytes: 9,
        mtime_ns: 10,
    }
}

fn expected() -> Entry {
    let mut e = Entry::new("a/x.h5".into(), Some(7));
    e.group = "sub-01".into();
    e.links = vec![
        ("target".into(), "b/t.h5".into()),
        ("coil_map".into(), "c/m.h5".into()),
    ];
    e
}

#[test]
fn every_mapped_field_lands_on_its_entry_field() {
    let e = full().entry();
    assert_eq!(e, expected());
    assert_eq!(e.link("target"), Some("b/t.h5"));
    assert_eq!(e.link("coil_map"), Some("c/m.h5"));
    assert!(e.derived.is_empty() && e.meta.is_empty());
}

#[test]
fn absent_optionals_give_no_link_and_no_slice() {
    let r = Record {
        slice: None,
        target_path: None,
        coil_map_path: None,
        ..full()
    };
    let e = r.entry();
    assert_eq!((e.slice, e.links.len()), (None, 0));
    let only_coil = Record {
        target_path: None,
        ..full()
    };
    assert_eq!(
        only_coil.entry().links,
        [("coil_map".into(), "c/m.h5".into())]
    );
}

#[test]
fn unmapped_fields_do_not_reach_the_entry() {
    let r = Record {
        id: "other".into(),
        contrast: "FLAIR".into(),
        site: None,
        split_hint: None,
        size_bytes: 0,
        ..full()
    };
    assert_eq!(r.entry(), expected());
}

#[test]
fn a_planted_mismatch_is_not_equal() {
    let mut swapped = expected();
    swapped.links.reverse();
    assert_ne!(full().entry(), swapped);
    let mut wrong_group = expected();
    wrong_group.group = "sub-02".into();
    assert_ne!(full().entry(), wrong_group);
    let mut wrong_slice = expected();
    wrong_slice.slice = Some(8);
    assert_ne!(full().entry(), wrong_slice);
    let mut role = expected();
    role.links[0].0 = "coil_map".into();
    assert_ne!(full().entry(), role);
}
