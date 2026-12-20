//! The loader's snapshot records of the single route (`snapshot`), taken by a traced item on the
//! item path the untraced item takes: the three owner records with their keys and parameters,
//! `target` None under a stack, no coil record without `rss`, and the item itself unchanged.

use super::super::super::core::error::Error;
use super::super::super::plan::heads;
use super::super::super::sample::{Entry as Slot, Meta};
use super::super::index::Entry;
use super::super::item::Item;
use super::super::tests_files::{index, item, no_scope, scratch};
use super::super::trace::{Layout, Record, Trace};
use super::tests_family::{bytes, h5, linked, repetitions, s};

/// The single-route options with `set` replacing the defaults of the same name.
fn options(set: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut o = vec![("group".to_owned(), s("repetitions"))];
    o.extend(repetitions(&[]));
    for (k, v) in set {
        match o.iter_mut().find(|(n, _)| n == k) {
            Some(slot) => slot.1 = v.clone(),
            None => o.push(((*k).to_owned(), v.clone())),
        }
    }
    o
}

/// Three `(S=2, C=2, H=4, W=3)` repetitions of one group under `tag`.
fn group(tag: &str) -> Entry {
    let d = scratch(tag);
    let reps: Vec<String> = (0..3)
        .map(|r| h5(&d.join(format!("1001_T1{:02}.h5", r + 1)), [2, 2, 4, 3], r))
        .collect();
    linked(
        &reps[0],
        None,
        reps.iter().map(|p| ("rep", p.clone())).collect(),
    )
}

fn traced(o: Vec<(String, Meta)>, e: Entry) -> (Item, Vec<Record>, Item) {
    let idx = index("m4raw_group", o, vec![e]);
    let (f, h) = heads::open(&idx.family, &idx.options).unwrap();
    let (it, recs) = heads::item_traced(&*f, &h, &idx, 0, &no_scope()).unwrap();
    (it, recs, item(&idx, 0, &no_scope()).unwrap())
}

fn names(recs: &[Record]) -> Vec<&str> {
    recs.iter().map(|r| r.name).collect()
}

fn keys(r: &Record) -> Vec<(&str, bool)> {
    r.tensors
        .iter()
        .map(|(k, v)| (k.as_str(), v.is_some()))
        .collect()
}

fn param<'r>(r: &'r Record, name: &str) -> &'r Meta {
    &r.params.iter().find(|(k, _)| k == name).unwrap().1
}

fn image(r: &Record, label: &str) -> (Vec<usize>, Vec<u8>) {
    match r.tensors.iter().find(|(k, _)| k == label) {
        Some((_, Some(Slot::Image(img)))) => {
            (img.data().shape().to_vec(), img.data().bytes().to_vec())
        }
        other => panic!("{label}: no image, {other:?}"),
    }
}

#[test]
fn a_traced_item_records_the_repetitions_then_input_and_target_and_serves_the_same_item() {
    let (it, recs, plain) = traced(options(&[]), group("snap_mean"));
    assert_eq!(
        names(&recs),
        ["m4raw_repetitions", "m4raw_input_and_target"]
    );
    let reps = &recs[0];
    let want = [
        ("rep0", true),
        ("rep1", true),
        ("rep2", true),
        ("coil_maps", false),
    ];
    assert_eq!(keys(reps), want);
    assert_eq!(image(reps, "rep1").0, [2, 4, 3, 2]);
    assert_eq!(param(reps, "input_repetition"), &Meta::Int(0));
    assert_eq!(param(reps, "target_repetition"), &Meta::None);
    assert_eq!(param(reps, "slice_index"), &Meta::None);
    assert!(matches!(param(reps, "files"), Meta::List(f) if f.len() == 3));
    let pair = &recs[1];
    assert_eq!(keys(pair), [("input", true), ("target", true)]);
    assert_eq!(image(pair, "input"), image(reps, "rep0"));
    assert_eq!(param(pair, "target_mode"), &s("phase_aligned_mean"));
    assert_eq!(param(pair, "registered"), &Meta::Bool(false));
    assert_eq!(param(pair, "nex_shift_source"), &Meta::None);
    assert_eq!(bytes(&it), bytes(&plain));
}

#[test]
fn a_split_target_records_target_none() {
    let set = [
        ("target_mode", s("r2r")),
        ("repetition_stack", Meta::Bool(true)),
    ];
    let (_, recs, _) = traced(options(&set), group("snap_r2r"));
    assert_eq!(
        names(&recs),
        ["m4raw_repetitions", "m4raw_input_and_target"]
    );
    assert_eq!(keys(&recs[1]), [("input", true), ("target", false)]);
    assert_eq!(param(&recs[1], "target_mode"), &s("r2r"));
}

#[test]
fn an_n2n_stack_records_target_none() {
    let (_, recs, _) = traced(
        options(&[("repetition_stack", Meta::Bool(true))]),
        group("snap_n2n"),
    );
    assert_eq!(keys(&recs[1]), [("input", true), ("target", false)]);
}

#[test]
fn rss_adds_the_coil_record_after_the_combine() {
    let (it, recs, plain) = traced(
        options(&[("coil_processing_mode", s("rss"))]),
        group("snap_rss"),
    );
    let want = [
        "m4raw_repetitions",
        "m4raw_input_and_target",
        "m4raw_coil_processing",
    ];
    assert_eq!(names(&recs), want);
    let coil = &recs[2];
    assert_eq!(keys(coil), [("input", true), ("target", true)]);
    assert_eq!(param(coil, "coil_processing_mode"), &s("rss"));
    // The record is the served, combined input.
    let served = it.subject.image("input").unwrap().data();
    assert_eq!(
        image(coil, "input"),
        (served.shape().to_vec(), served.bytes().to_vec())
    );
    assert_eq!(bytes(&it), bytes(&plain));
}

#[test]
fn a_member_whose_owner_records_nothing_refuses() {
    let idx = index(
        "m4raw_group",
        super::tests_family::given(&[("group", s("merged"))]),
        vec![group("snap_m")],
    );
    let (f, h) = heads::open(&idx.family, &idx.options).unwrap();
    let got = heads::item_traced(&*f, &h, &idx, 0, &no_scope());
    assert!(
        matches!(&got, Err(Error::Unsupported(t)) if t.contains("no loader snapshot records")),
        "{:?}",
        got.err()
    );
}

#[test]
fn a_tap_whose_stage_never_runs_raises() {
    let mut t = Trace::default();
    t.after(
        "NoSuchStage",
        "m4raw_coil_processing",
        &[],
        Layout::Served,
        Vec::new(),
    );
    let err = t.finish().unwrap_err();
    assert!(format!("{err:?}").contains("NoSuchStage"), "{err:?}");
}
