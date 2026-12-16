//! The `MetaTaskUndersample` and `ComplementaryRepMasking` checks refuse each violation with the
//! owner's text, accept a legal value, and refuse a name the spec does not list.

use super::super::super::sample::args::Args;
use super::super::super::sample::subject::Meta;
use super::super::stage_kinds::row;

fn run(kind: &str, given: &[(&str, Meta)]) -> Result<(), String> {
    let c = row(kind)
        .and_then(|r| r.check.as_ref())
        .expect("a check row");
    let given: Vec<_> = given
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    let args = Args::new(c.spec, &given).map_err(|r| r.to_string())?;
    (c.run)(&args).map_err(|r| r.to_string())
}

fn s(x: &str) -> Meta {
    Meta::Str(x.into())
}

fn rep(a: Meta, cf: Meta, mode: Meta) -> Result<(), String> {
    run(
        "ComplementaryRepMasking",
        &[("acceleration", a), ("center_fraction", cf), ("mode", mode)],
    )
}

#[test]
fn meta_task_accepts_none_and_a_finite_number_and_refuses_the_rest_as_the_owner_does() {
    let ok = |v| run("MetaTaskUndersample", &[("acceleration", v)]);
    assert!(ok(Meta::None).is_ok() && ok(Meta::Int(4)).is_ok() && ok(Meta::Float(2.5)).is_ok());
    let text = |shown: &str| {
        format!("MetaTaskUndersample acceleration must be a finite number or None, got {shown}.")
    };
    assert_eq!(ok(Meta::Float(f64::NAN)).unwrap_err(), text("nan"));
    assert_eq!(ok(Meta::Float(f64::INFINITY)).unwrap_err(), text("inf"));
    assert_eq!(ok(Meta::Bool(true)).unwrap_err(), text("True"));
    assert_eq!(ok(s("2")).unwrap_err(), text("'2'"));
}

#[test]
fn rep_masking_refuses_a_mode_an_acceleration_and_a_centre_fraction_as_the_owner_does() {
    let f = Meta::Float;
    assert!(rep(f(4.0), f(0.08), s("same")).is_ok());
    assert!(rep(s("4"), f(0.08), s("same")).is_ok());
    assert_eq!(
        rep(f(4.0), f(0.08), s("x")).unwrap_err(),
        "complementary_rep_masking: unknown mode 'x'. Valid: ['complementary', 'full_target', \
         'independent', 'same']."
    );
    assert_eq!(
        rep(f(0.5), f(0.08), s("same")).unwrap_err(),
        "acceleration must be >= 1, got 0.5."
    );
    assert_eq!(
        rep(f(f64::NAN), f(0.08), s("same")).unwrap_err(),
        "acceleration must be >= 1, got nan."
    );
    assert_eq!(
        rep(f(4.0), f(1.0), s("same")).unwrap_err(),
        "center_fraction must be in [0, 1), got 1.0."
    );
    assert_eq!(
        rep(Meta::None, f(0.08), s("same")).unwrap_err(),
        "float() argument must be a string or a real number, not 'NoneType'"
    );
}

#[test]
fn both_checks_refuse_a_name_the_spec_does_not_list_and_rep_masking_names_seed_and_pattern() {
    let bad = run(
        "MetaTaskUndersample",
        &[("acceleration", Meta::None), ("x", Meta::Int(1))],
    );
    assert!(bad.unwrap_err().contains("\"x\""));
    let named = run(
        "ComplementaryRepMasking",
        &[
            ("acceleration", Meta::Float(4.0)),
            ("center_fraction", Meta::Float(0.08)),
            ("mode", s("same")),
            ("seed", Meta::Int(3)),
            ("pattern", s("cartesian_1d")),
        ],
    );
    assert!(named.is_ok());
    assert!(run("ComplementaryRepMasking", &[("nope", Meta::Int(1))]).is_err());
}
