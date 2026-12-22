//! Each rule `Args` and `Spec` enforce, with a planted violation that turns it red.

use super::super::super::core::error::Error;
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
fn only_number_or_bool_reads_a_bool_as_a_number() {
    let mut g = ok();
    g.push(("free".into(), Meta::Bool(true)));
    let a = Args::new(&SPEC, &g).unwrap();
    assert_eq!(a.number_or_bool("free").unwrap(), Some(1.0));
    let r = a.number("free").unwrap_err();
    assert_eq!(r.class(), Class::Type);
    assert_eq!(
        r.to_string(),
        "Probe option free: Bool(true) is not a number"
    );
    let mut g = ok();
    g.push(("free".into(), Meta::Str("x".into())));
    let a = Args::new(&SPEC, &g).unwrap();
    assert_eq!(a.number_or_bool("free").unwrap_err().class(), Class::Type);
    assert_eq!(
        Args::new(&SPEC, &ok())
            .unwrap()
            .number_or_bool("free")
            .unwrap(),
        None
    );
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

static PER: Spec = Spec {
    name: "Per",
    options: &[
        Opt::required("v", Ty::Any),
        Opt::required("r", Ty::Any),
        Opt::required("inc", Ty::Maybe(&Ty::Texts)),
    ],
};

fn per(v: Meta, r: Meta, inc: Meta) -> Vec<(String, Meta)> {
    given(&[("v", v), ("r", r), ("inc", inc)])
}

#[test]
fn a_per_image_value_is_one_value_or_a_map_and_a_missing_image_is_a_key_error() {
    let num = |m: &Meta| number_of(m);
    let one = per(Meta::Float(0.5), Meta::None, Meta::None);
    let a = Args::new(&PER, &one).unwrap();
    assert_eq!(
        a.per_image("v", Ty::Number, num).unwrap().get("x").unwrap(),
        0.5
    );
    let map = per(
        Meta::Map(vec![("t1".into(), Meta::Int(2))]),
        Meta::None,
        Meta::None,
    );
    let a = Args::new(&PER, &map).unwrap();
    let p = a.per_image("v", Ty::Number, num).unwrap();
    assert_eq!(p.get("t1").unwrap(), 2.0);
    assert!(matches!(p.get("t2"), Err(Error::Key(k)) if k == "t2"));
}

#[test]
fn a_mistyped_per_image_value_is_refused_by_option_name() {
    let g = per(
        Meta::Map(vec![("t1".into(), Meta::Str("x".into()))]),
        Meta::None,
        Meta::None,
    );
    let a = Args::new(&PER, &g).unwrap();
    let r = a.per_image("v", Ty::Number, number_of).unwrap_err();
    assert_eq!(r.class(), Class::Type);
    assert!(r.to_string().starts_with("Per option v:"), "{r}");
    let g = per(Meta::Bool(true), Meta::None, Meta::None);
    assert!(
        Args::new(&PER, &g)
            .unwrap()
            .per_image("v", Ty::Number, number_of)
            .is_err()
    );
}

#[test]
fn a_range_is_two_numbers_and_texts_may_be_none() {
    let pair = Meta::Tuple(vec![Meta::Int(0), Meta::Float(0.25)]);
    let g = per(Meta::None, pair, Meta::None);
    let a = Args::new(&PER, &g).unwrap();
    assert_eq!(a.range("r").unwrap(), (0.0, 0.25));
    assert_eq!(a.maybe_texts("inc").unwrap(), None);
    for bad in [
        Meta::List(vec![Meta::Int(1)]),
        Meta::Str("ab".into()),
        Meta::List(vec![Meta::Int(1); 3]),
    ] {
        let g = per(Meta::None, bad, Meta::None);
        assert!(Args::new(&PER, &g).unwrap().range("r").is_err());
    }
}

#[test]
fn a_wide_value_is_read_without_truncation_and_anything_else_is_refused() {
    assert_eq!(wide_of(&Meta::Int(-1)), Some(u64::MAX));
    assert_eq!(wide_of(&Meta::Int(i64::MAX)), Some(i64::MAX as u64));
    assert_eq!(
        wide_of(&Meta::Str("9223372036854775808".into())),
        Some(1 << 63)
    );
    assert_eq!(
        wide_of(&Meta::Str("18446744073709551615".into())),
        Some(u64::MAX)
    );
    for bad in [
        Meta::Str("18446744073709551616".into()),
        Meta::Str("x".into()),
        Meta::Float(1.0),
    ] {
        assert_eq!(wide_of(&bad), None);
    }
}

#[test]
fn rows_counts_and_sixes_are_refused_by_name_when_the_wrong_shape() {
    let row = |x: f64| Meta::List(vec![Meta::Float(x); 3]);
    assert_eq!(rows_of(&Meta::List(vec![row(0.5)])), Some(vec![[0.5; 3]]));
    assert_eq!(rows_of(&Meta::List(vec![])), Some(vec![]));
    assert_eq!(
        rows_of(&Meta::List(vec![Meta::List(vec![Meta::Float(1.0)])])),
        None
    );
    assert_eq!(count_of(&Meta::Float(1.0)), None);
    let pair = Meta::Tuple(vec![Meta::Int(1), Meta::Int(3)]);
    let g = per(Meta::None, pair, Meta::None);
    assert_eq!(
        Args::new(&PER, &g).unwrap().count_range("r").unwrap(),
        (1, 3)
    );
    let g = per(
        Meta::None,
        Meta::Tuple(vec![Meta::Int(1), Meta::Float(3.0)]),
        Meta::None,
    );
    let r = Args::new(&PER, &g).unwrap().count_range("r").unwrap_err();
    assert!(r.to_string().starts_with("Per option r:"), "{r}");
    let g = per(
        Meta::None,
        Meta::List(vec![Meta::Float(1.0); 5]),
        Meta::None,
    );
    assert!(Args::new(&PER, &g).unwrap().six("r").is_err());
}

static TYPED: Spec = Spec {
    name: "Typed",
    options: &[Opt::required("f", Ty::Float), Opt::required("n", Ty::Ints)],
};

#[test]
fn a_float_takes_an_int_never_a_bool_and_ints_are_a_list_of_ints() {
    let ok = given(&[
        ("f", Meta::Float(0.5)),
        ("n", Meta::List(vec![Meta::Int(1), Meta::Int(2)])),
    ]);
    let a = Args::new(&TYPED, &ok).unwrap();
    assert_eq!(
        (a.float("f").unwrap(), a.ints("n").unwrap()),
        (0.5, vec![1, 2])
    );
    let n = Meta::List(vec![]);
    let int = given(&[("f", Meta::Int(1)), ("n", n.clone())]);
    let a = Args::new(&TYPED, &int).unwrap();
    assert_eq!(a.float("f").unwrap(), 1.0);
    for (f, n) in [
        (Meta::Bool(true), n.clone()),
        (Meta::Str("x".into()), n.clone()),
    ] {
        let r = Args::new(&TYPED, &given(&[("f", f), ("n", n)])).unwrap_err();
        assert_eq!(r.class(), Class::Type);
        assert!(r.to_string().starts_with("Typed option f:"), "{r}");
    }
    for n in [Meta::List(vec![Meta::Float(1.0)]), Meta::Int(3)] {
        let r = Args::new(&TYPED, &given(&[("f", Meta::Float(0.5)), ("n", n)])).unwrap_err();
        assert_eq!(r.class(), Class::Type);
        assert!(r.to_string().starts_with("Typed option n:"), "{r}");
    }
}
