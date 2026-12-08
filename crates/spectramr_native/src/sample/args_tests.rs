//! Each rule `Args` and `Spec` enforce, with a planted violation that turns it red.

use super::super::super::core::refusal::{Class, Refusal};
use super::*;

static SPEC: Spec = Spec {
    name: "Probe",
    options: &[
        Opt::required("name", Ty::Text),
        Opt::required("on", Ty::Bool),
        Opt::required("n", Ty::Maybe(&Ty::Int)),
        Opt::any("free"),
    ],
};

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn ok() -> Vec<(String, Meta)> {
    given(&[
        ("name", Meta::Str("a".into())),
        ("on", Meta::Bool(true)),
        ("n", Meta::None),
    ])
}

fn refused(g: &[(String, Meta)]) -> Refusal {
    Args::new(&SPEC, g).expect_err("the call is refused")
}

#[test]
fn a_valid_call_binds_reads_and_finishes() {
    let g = ok();
    let a = Args::new(&SPEC, &g).unwrap();
    assert_eq!(a.text("name").unwrap(), "a");
    assert!(a.flag("on").unwrap());
    a.get("n").unwrap();
    a.finish().unwrap();
}

#[test]
fn an_unknown_option_is_refused_with_the_names_it_has() {
    let mut g = ok();
    g.push(("mode".into(), Meta::Int(1)));
    let r = refused(&g);
    assert_eq!(r.class(), Class::Value);
    assert_eq!(
        r.to_string(),
        r#"Probe has no option "mode"; its options are ["name", "on", "n", "free"]"#
    );
}

#[test]
fn a_missing_required_option_is_refused_by_name() {
    let g = given(&[("name", Meta::Str("a".into())), ("on", Meta::Bool(true))]);
    let r = refused(&g);
    assert_eq!(r.class(), Class::Value);
    assert_eq!(
        r.to_string(),
        "Probe option n is required and was not given"
    );
}

#[test]
fn an_option_given_twice_is_refused() {
    let mut g = ok();
    g.push(("on".into(), Meta::Bool(false)));
    assert_eq!(refused(&g).to_string(), "Probe option on is given twice");
}

#[test]
fn a_value_of_the_wrong_type_is_refused_as_a_type_error() {
    let mut g = ok();
    g[1].1 = Meta::Int(1);
    let r = refused(&g);
    assert_eq!(r.class(), Class::Type);
    assert_eq!(r.to_string(), "Probe option on: Int(1) is not a bool");
    let mut g = ok();
    g[2].1 = Meta::Str("x".into());
    assert_eq!(
        refused(&g).to_string(),
        "Probe option n: Str(\"x\") is not an int or None"
    );
}

#[test]
fn an_untyped_option_is_checked_by_the_read_that_takes_it() {
    let mut g = ok();
    g.push(("free".into(), Meta::Float(0.5)));
    let a = Args::new(&SPEC, &g).unwrap();
    let r = a.text("free").unwrap_err();
    assert_eq!((r.class(), a.number("free").unwrap()), (Class::Type, 0.5));
}

#[test]
fn an_option_no_read_asked_for_is_refused_at_finish() {
    let g = ok();
    let a = Args::new(&SPEC, &g).unwrap();
    a.text("name").unwrap();
    assert_eq!(
        a.finish().unwrap_err().to_string(),
        "Probe option on was given and not read"
    );
}

#[test]
fn a_read_of_an_undeclared_name_is_refused() {
    let g = ok();
    let a = Args::new(&SPEC, &g).unwrap();
    assert!(
        a.text("other")
            .unwrap_err()
            .to_string()
            .contains("not declared")
    );
}

#[test]
fn texts_admit_a_list_or_tuple_of_text_only() {
    let ty = Ty::Texts;
    let text = |s: &str| Meta::Str(s.into());
    assert!(ty.admits(&Meta::List(vec![text("a")])));
    assert!(ty.admits(&Meta::Tuple(vec![])));
    assert!(!ty.admits(&Meta::List(vec![text("a"), Meta::Int(1)])));
    assert!(!ty.admits(&text("a")));
}
