//! `heads::split` and `heads_fault`, each rule with a planted violation: a per-arm `head.` option
//! forwarded under the stage's name, a mapped index option the source does not list a table fault, a
//! `head.` option for an undeclared stage and a malformed one raising at index build naming the
//! source and the stage, a pinned option given first and refused per arm, and a row declaring a
//! stage or an option twice; a `head.` option outside the row's `per_arm` refused naming source,
//! stage and option, and a per-arm option listed twice, or also mapped or pinned, a table fault.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::super::sample::args::{Spec, Ty};
use super::heads::{Fixed, Head, heads_fault, split};
use super::kinds::ALIASES;
use super::options::req;
use super::sources::{SOURCES, head, table_fault};

static PROBE: Spec = Spec {
    name: "probe",
    options: &[
        req("n", Ty::Int),
        req("shared", Ty::Int),
        req("znorm_masked", Ty::Bool),
    ],
};

const HEADS: &[Head] = &[
    Head {
        stage: "ZNormalization",
        fixed: &[],
        options: &[("masked", "znorm_masked")],
        per_arm: &["include", "exclude"],
    },
    Head {
        stage: "Fit",
        fixed: &[],
        options: &[("size", "shared")],
        per_arm: &[],
    },
];

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn value_error(options: &[(String, Meta)]) -> String {
    match split("probe", HEADS, options) {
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
    let (family, heads) = split("probe", HEADS, &options).unwrap();
    let names: Vec<&str> = family.iter().map(|(n, _)| n.as_str()).collect();
    // A mapped index option is the source's own too: the family reads it and it is advertised.
    assert_eq!(names, ["n", "shared", "znorm_masked"]);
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
    let fault = heads_fault("probe", &PROBE, &twice).unwrap();
    assert!(
        fault.contains("declares head stage \"ZNormalization\" twice"),
        "{fault}"
    );
    let mapped = [Head {
        stage: "Fit",
        fixed: &[],
        options: &[("size", "a"), ("size", "b")],
        per_arm: &[],
    }];
    let fault = heads_fault("probe", &PROBE, &mapped).unwrap();
    assert!(
        fault.contains("maps head option \"size\" of \"Fit\" twice"),
        "{fault}"
    );
    assert_eq!(heads_fault("probe", &PROBE, HEADS), None);
    assert_eq!(table_fault(SOURCES, ALIASES), None);
}

const PINNED: &[Head] = &[Head {
    stage: "ZNormalization",
    options: &[("masked", "znorm_masked")],
    fixed: &[("exclude", Fixed::None), ("include", Fixed::Texts(&["t1"]))],
    per_arm: &[],
}];

#[test]
fn a_pinned_option_is_given_first_and_stays_out_of_the_index_options() {
    let options = given(&[
        ("n", Meta::Int(1)),
        ("shared", Meta::Int(8)),
        ("znorm_masked", Meta::Bool(false)),
    ]);
    let (family, heads) = split("probe", PINNED, &options).unwrap();
    assert_eq!(
        family,
        given(&[
            ("n", Meta::Int(1)),
            ("shared", Meta::Int(8)),
            ("znorm_masked", Meta::Bool(false))
        ])
    );
    let include = Meta::List(vec![Meta::Str("t1".into())]);
    assert_eq!(
        heads[0].1,
        given(&[
            ("exclude", Meta::None),
            ("include", include),
            ("masked", Meta::Bool(false))
        ])
    );
}

#[test]
fn a_per_arm_option_colliding_with_a_pinned_one_is_refused() {
    let options = given(&[("head.ZNormalization.include", Meta::None)]);
    let Err(Error::Value(text)) = split("probe", PINNED, &options) else {
        panic!("a per-arm option naming a pinned one must raise a ValueError")
    };
    assert!(
        text.contains("dataset \"probe\" head stage \"ZNormalization\" pins option \"include\""),
        "{text}"
    );
}

#[test]
fn an_option_both_mapped_and_pinned_is_a_table_fault() {
    let both = [Head {
        stage: "ZNormalization",
        options: &[("masked", "znorm_masked")],
        fixed: &[("masked", Fixed::Bool(true))],
        per_arm: &[],
    }];
    let fault = heads_fault("probe", &PROBE, &both).unwrap();
    assert!(
        fault.contains("maps head option \"masked\" of \"ZNormalization\" twice"),
        "{fault}"
    );
    assert_eq!(heads_fault("probe", &PROBE, PINNED), None);
    assert_eq!(Fixed::Texts(&["a", "b"]).repr(), "['a', 'b']");
    assert_eq!(Fixed::Float(1.0).repr(), "1.0");
}

#[test]
fn an_alias_has_exactly_its_kinds_heads() {
    for a in ALIASES {
        let kind = SOURCES.iter().find(|r| r.name == a.kind).unwrap();
        let got = head(a.spec.name).unwrap();
        assert!(
            std::ptr::eq(got, kind.head),
            "{} does not resolve to {}'s heads",
            a.spec.name,
            a.kind
        );
    }
    assert!(ALIASES.iter().any(|a| a.spec.name == "bids_paired"));
}

#[test]
fn a_head_option_outside_per_arm_is_refused_naming_source_stage_and_option() {
    let text = value_error(&given(&[("head.ZNormalization.masked", Meta::Bool(true))]));
    assert!(
        text.contains(
            "dataset \"probe\" head stage \"ZNormalization\" takes no per-arm option \"masked\""
        ),
        "{text}"
    );
    let text = value_error(&given(&[("head.Fit.size", Meta::Int(3))]));
    assert!(text.contains("takes no per-arm option \"size\""), "{text}");
}

#[test]
fn a_per_arm_option_also_mapped_pinned_or_listed_twice_is_a_table_fault() {
    let planted: [&[Head]; 3] = [
        &[Head {
            stage: "ZNormalization",
            options: &[("masked", "znorm_masked")],
            fixed: &[],
            per_arm: &["masked"],
        }],
        &[Head {
            stage: "ZNormalization",
            options: &[],
            fixed: &[("include", Fixed::None)],
            per_arm: &["include"],
        }],
        &[Head {
            stage: "ZNormalization",
            options: &[],
            fixed: &[],
            per_arm: &["include", "include"],
        }],
    ];
    for heads in planted {
        let fault = heads_fault("probe", &PROBE, heads).unwrap();
        assert!(
            fault.contains("head stage \"ZNormalization\" lists per-arm option"),
            "{fault}"
        );
    }
}

#[test]
fn a_mapped_index_option_the_source_does_not_list_is_a_table_fault() {
    let unlisted = [Head {
        stage: "ZNormalization",
        options: &[("masked", "not_an_option_of_probe")],
        fixed: &[],
        per_arm: &[],
    }];
    let fault = heads_fault("probe", &PROBE, &unlisted).unwrap();
    assert!(
        fault.contains(
            "head stage \"ZNormalization\" maps index option \"not_an_option_of_probe\", which \
             the source does not list"
        ),
        "{fault}"
    );
}

#[test]
fn table_fault_reports_a_rows_head_fault() {
    let mut rows = SOURCES.to_vec();
    rows[0].head = &[
        Head {
            stage: "ZNormalization",
            options: &[],
            fixed: &[],
            per_arm: &[],
        },
        Head {
            stage: "ZNormalization",
            options: &[],
            fixed: &[],
            per_arm: &[],
        },
    ];
    let fault = table_fault(&rows, ALIASES).expect("a duplicated head is a table fault");
    assert!(
        fault.contains(&format!(
            "source {:?} declares head stage \"ZNormalization\" twice",
            rows[0].name
        )),
        "{fault}"
    );
    rows[0].head = &[Head {
        stage: "ZNormalization",
        options: &[("masked", "not_an_option")],
        fixed: &[],
        per_arm: &[],
    }];
    let fault = table_fault(&rows, ALIASES).expect("an unlisted mapped option is a table fault");
    assert!(
        fault.contains("maps index option \"not_an_option\""),
        "{fault}"
    );
}
