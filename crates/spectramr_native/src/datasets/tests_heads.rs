//! `heads::split` and `heads_fault`, each rule with a planted violation: a per-arm `head.` option
//! forwarded under the stage's name, an index option only a head reads kept from the family, a
//! `head.` option for an undeclared stage and a malformed one raising at index build naming the
//! source and the stage, and a row declaring a stage or a mapped option twice.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::super::sample::args::{Spec, Ty};
use super::heads::{Head, heads_fault, split};
use super::options::req;
use super::sources::{SOURCES, table_fault};

static PROBE: Spec = Spec {
    name: "probe",
    options: &[req("n", Ty::Int), req("shared", Ty::Int)],
};

const HEADS: &[Head] = &[
    Head {
        stage: "ZNormalization",
        options: &[("masked", "znorm_masked")],
    },
    Head {
        stage: "Fit",
        options: &[("size", "shared")],
    },
];

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn value_error(options: &[(String, Meta)]) -> String {
    match split("probe", &PROBE, HEADS, options) {
        Err(Error::Value(text)) => text,
        other => panic!("expected a ValueError, got {:?}", other.map(|_| ())),
    }
}

#[test]
fn a_per_arm_head_option_reaches_its_stage_and_not_the_family() {
    let options = given(&[
        ("n", Meta::Int(1)),
        ("shared", Meta::Int(8)),
        ("znorm_masked", Meta::Bool(false)),
        (
            "head.ZNormalization.include",
            Meta::List(vec![Meta::Str("t1".into())]),
        ),
    ]);
    let (family, heads) = split("probe", &PROBE, HEADS, &options).unwrap();
    let names: Vec<&str> = family.iter().map(|(n, _)| n.as_str()).collect();
    // `znorm_masked` only a head reads; `shared` the family reads too.
    assert_eq!(names, ["n", "shared"]);
    assert_eq!(heads[0].0, "ZNormalization");
    let z: Vec<&str> = heads[0].1.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(z, ["masked", "include"]);
    assert_eq!(heads[1].1, given(&[("size", Meta::Int(8))]));
}

#[test]
fn a_head_option_for_an_undeclared_stage_names_the_source_and_the_stage() {
    let text = value_error(&given(&[(
        "head.CoilCombineTransform.mode",
        Meta::Str("rss".into()),
    )]));
    assert!(
        text.contains("dataset \"probe\" has no head stage \"CoilCombineTransform\""),
        "{text}"
    );
}

#[test]
fn a_malformed_head_option_raises() {
    for bad in [
        "head.ZNormalization",
        "head..masked",
        "head.ZNormalization.",
    ] {
        let text = value_error(&given(&[(bad, Meta::Bool(true))]));
        assert!(
            text.contains("is not head.<Stage>.<option>"),
            "{bad}: {text}"
        );
    }
}

#[test]
fn a_row_declaring_a_head_twice_is_a_table_fault() {
    let twice = [HEADS[0], HEADS[0]];
    let fault = heads_fault("probe", &twice).unwrap();
    assert!(
        fault.contains("declares head stage \"ZNormalization\" twice"),
        "{fault}"
    );
    let mapped = [Head {
        stage: "Fit",
        options: &[("size", "a"), ("size", "b")],
    }];
    let fault = heads_fault("probe", &mapped).unwrap();
    assert!(
        fault.contains("maps head option \"size\" of \"Fit\" twice"),
        "{fault}"
    );
    assert_eq!(heads_fault("probe", HEADS), None);
    assert_eq!(table_fault(SOURCES), None);
}
