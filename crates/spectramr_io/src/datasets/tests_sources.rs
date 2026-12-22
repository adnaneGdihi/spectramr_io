//! The `sources!` table and the option reader over `Args`, each rule with a planted violation:
//! an unknown, mistyped, missing and repeated option (a `ValueError` naming the option), an option
//! no read asked for, a name two rows share, a spec that names another source, an option a spec
//! lists twice.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::super::sample::args::{Spec, Ty};
use super::family;
use super::options::{Options, opt, req};
use super::retired::RETIRED;
use super::sources::{SOURCES, Source, table_fault};

static PROBE: Spec = Spec {
    name: "probe",
    options: &[req("n", Ty::Int), opt("x", Ty::Any), opt("y", Ty::Any)],
};

static TWICE: Spec = Spec {
    name: "flow_synthetic",
    options: &[opt("a", Ty::Int), opt("a", Ty::Int)],
};

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect()
}

fn png() -> Vec<(String, Meta)> {
    given(&[
        ("precision", Meta::Str("single".into())),
        ("compute", Meta::None),
    ])
}

/// The refusal `family::parse` raises for `options`, which must be a `ValueError`.
fn value_error(name: &str, options: &[(String, Meta)]) -> String {
    match family::parse(name, options).err() {
        Some(Error::Value(text)) => text,
        other => panic!("{name} {options:?}: expected a ValueError, got {other:?}"),
    }
}

#[test]
fn a_valid_call_builds() {
    assert!(family::parse("png_paired", &png()).is_ok());
}

#[test]
fn an_unknown_option_is_refused_by_name() {
    let mut o = png();
    o.push(("bogus".into(), Meta::Int(1)));
    assert!(value_error("png_paired", &o).contains(r#"no option "bogus""#));
}

#[test]
fn a_mistyped_option_is_a_value_error_naming_it() {
    let mut o = png();
    o[0].1 = Meta::Int(1);
    assert!(value_error("png_paired", &o).contains("option precision"));
    let mut m = given(&[
        ("group", Meta::Str("repetitions".into())),
        ("use_repetitions", Meta::Str("yes".into())),
    ]);
    m.extend(png());
    assert!(value_error("m4raw_group", &m).contains("use_repetitions"));
}

#[test]
fn a_missing_required_option_is_refused_by_name() {
    let o = given(&[("compute", Meta::None)]);
    assert!(value_error("png_paired", &o).contains("option precision is required"));
}

#[test]
fn a_repeated_option_is_refused_by_name() {
    let mut o = png();
    o.push(o[1].clone());
    assert!(value_error("png_paired", &o).contains("option compute is given twice"));
}

#[test]
fn an_unknown_family_is_refused_with_the_known_ones() {
    let text = value_error("nope", &[]);
    assert!(text.contains("unknown dataset family") && text.contains("png_paired"));
}

#[test]
fn an_option_no_read_asked_for_is_refused_at_finish() {
    let all = given(&[("n", Meta::Int(1)), ("x", Meta::Float(0.5))]);
    let o = Options::new(&PROBE, &all).unwrap();
    assert_eq!(o.int("n").unwrap(), 1);
    let Err(Error::Value(text)) = o.finish() else {
        panic!("an unread option must raise a ValueError");
    };
    assert!(text.contains("option x was given and not read"), "{text}");
}

#[test]
fn a_float_read_counts_as_read_takes_an_int_and_refuses_a_bool() {
    let all = given(&[
        ("n", Meta::Int(1)),
        ("x", Meta::Float(0.5)),
        ("y", Meta::Int(2)),
    ]);
    let o = Options::new(&PROBE, &all).unwrap();
    assert_eq!(o.int("n").unwrap(), 1);
    assert_eq!(o.float("x").unwrap(), 0.5);
    assert_eq!(o.float("y").unwrap(), 2.0);
    o.finish().unwrap();
    let list = |v: &[Meta]| Meta::List(v.to_vec());
    let all = given(&[
        ("n", Meta::Int(1)),
        ("x", Meta::Bool(true)),
        ("y", list(&[Meta::Int(2), Meta::Float(0.5)])),
    ]);
    let o = Options::new(&PROBE, &all).unwrap();
    assert!(matches!(o.float("x"), Err(Error::Value(t)) if t.contains("not a float")));
    assert_eq!(o.numbers("y").unwrap(), [2.0, 0.5]);
    let all = given(&[("n", Meta::Int(1)), ("y", list(&[Meta::Bool(true)]))]);
    let o = Options::new(&PROBE, &all).unwrap();
    assert!(matches!(o.numbers("y"), Err(Error::Value(t)) if t.contains("a list of numbers")));
}

#[test]
fn a_read_of_an_absent_or_undeclared_option_is_refused() {
    let all = given(&[("n", Meta::Int(1))]);
    let o = Options::new(&PROBE, &all).unwrap();
    assert!(matches!(o.float("x"), Err(Error::Value(t)) if t.contains("option x is required")));
    assert!(matches!(o.maybe_int("z"), Err(Error::Value(t)) if t.contains("not declared")));
    assert!(!o.given("z"));
    assert!(matches!(o.finish(), Err(Error::Value(t)) if t.contains("option z")));
}

#[test]
fn the_table_is_well_formed() {
    assert_eq!(table_fault(SOURCES, RETIRED), None);
    assert_eq!(SOURCES.len(), family::names().len());
}

#[test]
fn a_source_declared_twice_is_a_fault() {
    let planted = [SOURCES[0], SOURCES[0]];
    let fault = table_fault(&planted, &[]).expect("a duplicate name is a fault");
    assert!(
        fault.contains("flow_synthetic") && fault.contains("twice"),
        "{fault}"
    );
}

#[test]
fn a_spec_that_names_another_source_is_a_fault() {
    let planted = [Source {
        spec: SOURCES[1].spec,
        ..SOURCES[0]
    }];
    assert!(table_fault(&planted, &[]).is_some_and(|f| f.contains("pde_burgers")));
}

#[test]
fn an_option_a_spec_lists_twice_is_a_fault() {
    let planted = [Source {
        spec: &TWICE,
        ..SOURCES[0]
    }];
    assert!(table_fault(&planted, &[]).is_some_and(|f| f.contains("option \"a\" twice")));
}
