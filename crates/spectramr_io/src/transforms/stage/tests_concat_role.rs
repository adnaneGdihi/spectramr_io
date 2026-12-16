//! `ConcatRole` groups: run in order, private parts removed by the group that reads them, public
//! parts kept, and each refusal planted (the owner's M8e-3 ruling).

use super::super::super::super::core::error::Error;
use super::super::super::super::sample::args::Args;
use super::super::super::super::sample::array::Array;
use super::super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::super::super::sample::{Domain, Image, Kind};
use super::super::{Missing, Stage, StageCtx, StageSpec};
use super::ConcatRole;

fn texts(v: &[&str]) -> Meta {
    Meta::List(v.iter().map(|t| Meta::Str((*t).into())).collect())
}

fn group(keys: &[&str], into: &str) -> Meta {
    Meta::Map(vec![
        ("keys".into(), texts(keys)),
        ("into".into(), Meta::Str(into.into())),
    ])
}

fn built(given: Vec<(&str, Meta)>) -> Result<ConcatRole, String> {
    let given: Vec<(String, Meta)> = given.into_iter().map(|(k, v)| (k.into(), v)).collect();
    let a = Args::new(&ConcatRole::SPEC, &given).map_err(|e| e.to_string())?;
    let s = ConcatRole::build(&a).map_err(|e| e.to_string())?;
    a.finish().map_err(|e| e.to_string())?;
    Ok(s)
}

fn grouped(gs: Vec<Meta>) -> Result<ConcatRole, String> {
    built(vec![("groups", Meta::List(gs))])
}

fn plane(v: f32) -> Entry<'static> {
    let a = Array::owned(&[1, 1, 2, 1], vec![v, v + 0.5]).unwrap();
    Entry::Image(Image::new(a, None, Kind::Scalar, Domain::Image).unwrap())
}

fn subject(keys: &[&str]) -> Subject<'static> {
    let entries = keys
        .iter()
        .enumerate()
        .map(|(i, k)| ((*k).to_owned(), plane(i as f32)))
        .collect();
    Subject::new(entries).unwrap()
}

fn run(stage: &ConcatRole, s: &mut Subject<'static>) -> Result<(), Error> {
    stage.apply(s, &mut StageCtx::new(Err(Missing::Scope), 0, 1))
}

fn values(s: &Subject<'_>, k: &str) -> Vec<f32> {
    s.image(k).unwrap().data().view::<f32>().unwrap().to_vec()
}

#[test]
fn groups_run_in_order_and_remove_their_private_parts() {
    let stage = grouped(vec![
        group(&["_input_0", "_input_1"], "input"),
        group(&["_target_0", "_target_1"], "target"),
    ])
    .unwrap();
    let mut s = subject(&["_input_0", "_input_1", "_target_0", "_target_1"]);
    run(&stage, &mut s).unwrap();
    assert_eq!(values(&s, "input"), [0.0, 0.5, 1.0, 1.5]);
    assert_eq!(values(&s, "target"), [2.0, 2.5, 3.0, 3.5]);
    assert_eq!(s.image("input").unwrap().data().shape(), &[2, 1, 2, 1]);
    let left: Vec<&str> = s.keys().filter(|k| k.starts_with('_')).collect();
    assert!(
        left.is_empty(),
        "a private part was left in the item: {left:?}"
    );
}

#[test]
fn a_public_part_is_kept_and_a_private_into_is_read_by_a_later_group() {
    let stage = grouped(vec![
        group(&["t1", "_t2"], "_both"),
        group(&["_both", "t1"], "target"),
    ])
    .unwrap();
    let mut s = subject(&["t1", "_t2"]);
    run(&stage, &mut s).unwrap();
    assert!(s.contains("t1"));
    assert!(!s.contains("_t2") && !s.contains("_both"));
    assert_eq!(values(&s, "target"), [0.0, 0.5, 1.0, 1.5, 0.0, 0.5]);
}

#[test]
fn the_keys_into_form_is_one_group() {
    let short = built(vec![
        ("keys", texts(&["a", "b"])),
        ("into", Meta::Str("target".into())),
    ])
    .unwrap();
    let long = grouped(vec![group(&["a", "b"], "target")]).unwrap();
    assert_eq!(short.groups, long.groups);
}

#[test]
fn each_malformed_declaration_is_refused() {
    let cases: Vec<(Result<ConcatRole, String>, &str)> = vec![
        (grouped(vec![]), "has no group"),
        (grouped(vec![group(&[], "input")]), "joins no key"),
        (
            grouped(vec![group(&["a"], "input"), group(&["b"], "input")]),
            "writes \"input\" twice",
        ),
        (
            grouped(vec![group(&["a", "_b"], "_b"), group(&["_b"], "input")]),
            "one of its own parts",
        ),
        (
            grouped(vec![group(&["_a"], "input"), group(&["_a"], "target")]),
            "reads private key \"_a\" twice",
        ),
        (
            grouped(vec![group(&["_a", "_a"], "input")]),
            "reads private key \"_a\" twice",
        ),
        (
            grouped(vec![
                group(&["a"], "_x"),
                group(&["_x"], "b"),
                group(&["_x"], "c"),
            ]),
            "reads private key \"_x\" twice",
        ),
        (
            grouped(vec![group(&["a"], "_left")]),
            "writes private key \"_left\", which no later group reads",
        ),
        (
            built(vec![
                ("groups", Meta::List(vec![group(&["a"], "input")])),
                ("keys", texts(&["a"])),
                ("into", Meta::Str("t".into())),
            ]),
            "not both",
        ),
        (built(vec![]), "needs groups"),
        (
            built(vec![("groups", Meta::List(vec![Meta::Str("a".into())]))]),
            "groups",
        ),
        (
            built(vec![(
                "groups",
                Meta::List(vec![Meta::Map(vec![
                    ("keys".into(), texts(&["a"])),
                    ("into".into(), Meta::Str("i".into())),
                    ("copies".into(), texts(&["t"])),
                ])]),
            )]),
            "groups",
        ),
        (
            built(vec![
                ("groups", Meta::List(vec![group(&["a"], "input")])),
                ("copies", texts(&["target"])),
            ]),
            "copies",
        ),
        (
            built(vec![
                ("groups", Meta::List(vec![group(&["a"], "input")])),
                ("into", Meta::Str("t".into())),
            ]),
            "into",
        ),
    ];
    for (n, (got, want)) in cases.into_iter().enumerate() {
        let text = got
            .err()
            .unwrap_or_else(|| panic!("case {n} must be refused"));
        assert!(text.contains(want), "case {n}: {text:?} lacks {want:?}");
    }
}
