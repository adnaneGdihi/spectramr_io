//! `vendor_ids` on the M4Raw family: the stamp is required and an int when the option is on, absent
//! when it is off, and served last. The served tensor is checked against the owner in
//! `tests/unit/data/plane/datasets/test_vendor_tagged.py`.

use super::super::super::core::error::Error;
use super::super::super::sample::{Array, Meta, Subject};
use super::super::family::{self, Family};
use super::super::index::Entry;
use super::super::item::Item;
use super::super::steps::image_slot;
use super::vendor::last;

fn m4raw(vendor_ids: Option<bool>) -> Box<dyn Family> {
    let s = |v: &str| Meta::Str(v.into());
    let mut options: Vec<(String, Meta)> = [
        ("use_repetitions", Meta::Bool(true)),
        ("target_mode", s("complex_mean")),
        ("nex_target_exclude_input", Meta::Bool(false)),
        ("nex_fallback", s("error")),
        ("coil_processing_mode", s("none")),
        ("emit_alternate_input", Meta::Bool(false)),
        ("emit_heldout_repetitions", Meta::Bool(false)),
        ("emit_target_alt", Meta::Bool(false)),
        ("repetition_stack", Meta::Bool(false)),
        ("precision", s("single")),
        ("compute", Meta::None),
        ("group", s("repetitions")),
    ]
    .into_iter()
    .map(|(k, v)| (k.to_owned(), v))
    .collect();
    if let Some(on) = vendor_ids {
        options.push(("vendor_ids".into(), Meta::Bool(on)));
    }
    family::parse("m4raw_group", &options).unwrap()
}

fn entry(path: &str, stamps: &[(&str, Meta)]) -> Entry {
    let mut e = Entry::new(path.into(), None);
    e.meta = stamps
        .iter()
        .map(|(k, m)| ((*k).to_owned(), m.clone()))
        .collect();
    e
}

fn derive(vendor_ids: Option<bool>, mut entries: Vec<Entry>) -> Result<(), Error> {
    m4raw(vendor_ids).derive(&mut entries)
}

#[test]
fn stamped_entries_are_accepted_when_the_option_is_on() {
    let tagged = |p| {
        entry(
            p,
            &[
                ("file_id", Meta::Str("a".into())),
                ("vendor_id", Meta::Int(1)),
            ],
        )
    };
    derive(Some(true), vec![tagged("/d/a.h5"), tagged("/d/b.h5")]).unwrap();
    derive(None, vec![entry("/d/a.h5", &[])]).unwrap();
}

#[test]
fn an_entry_without_a_stamp_raises_the_owners_key_error_text() {
    let ok = entry("/d/a.h5", &[("vendor_id", Meta::Int(0))]);
    let err = derive(Some(true), vec![ok, entry("/d/z.h5", &[])]).unwrap_err();
    assert!(matches!(err, Error::Key(_)), "{err:?}");
    assert!(
        err.to_string()
            .contains("no vendor for /d/z.h5; it is not in the split's manifest"),
        "{err}"
    );
}

#[test]
fn a_stamp_that_is_not_an_int_raises() {
    let text = entry("/d/a.h5", &[("vendor_id", Meta::Str("ge".into()))]);
    let err = derive(Some(true), vec![text]).unwrap_err();
    assert!(err.to_string().contains("must be an int"), "{err}");
}

#[test]
fn the_served_order_ends_with_the_vendor_stamp_wherever_a_route_put_it() {
    let order = |keys: &[&str]| Item {
        subject: Subject::new(vec![(
            "input".to_owned(),
            image_slot(Array::owned(&[1, 1, 1, 1], vec![0f32]).unwrap()).unwrap(),
        )])
        .unwrap(),
        links: Vec::new(),
        order: keys.iter().map(|k| (*k).to_owned()).collect(),
        plain: Vec::new(),
        notes: Vec::new(),
    };
    let moved = last(order(&["input", "vendor_id", "slice_index", "extra"]));
    assert_eq!(moved.order, ["input", "slice_index", "extra", "vendor_id"]);
    assert_eq!(last(order(&["input", "target"])).order, ["input", "target"]);
}

#[test]
fn a_stamp_without_the_option_raises() {
    for given in [None, Some(false)] {
        let err = derive(
            given,
            vec![entry("/d/a.h5", &[("vendor_id", Meta::Int(0))])],
        )
        .unwrap_err();
        assert!(
            err.to_string().contains("needs the option vendor_ids"),
            "{err}"
        );
    }
}
