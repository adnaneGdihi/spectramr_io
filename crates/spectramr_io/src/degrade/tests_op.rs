//! The one option reader for degradations (`op.rs`), each rule with a planted violation.

use super::super::core::error::Error;
use super::super::core::meta::Meta;
use super::super::core::refusal::Refusal;
use super::super::sample::args::{Args, Spec};
use super::op::{OpSpec, bind, spec};
use super::tests::run;
use super::*;

fn num(k: &str, v: Meta) -> Vec<(String, Meta)> {
    vec![(k.to_owned(), v)]
}

fn x() -> Vec<C32> {
    (0..32).map(|i| C32::new(i as f32 * 0.1, 0.5)).collect()
}

fn coil_miscal(opts: &[(String, Meta)]) -> Result<Data<'static>> {
    let x = x();
    let shape = [1, 2, 4, 4];
    run(
        Source::Registry,
        "coil_miscal",
        shape,
        0.7,
        Data::Complex(&x),
        opts,
        &Draws::new(Vec::new()),
        1,
    )
}

fn complex(d: Data) -> Vec<C32> {
    match d {
        Data::Complex(v) => v.to_vec(),
        Data::Real(_) => panic!("a complex input stays complex"),
    }
}

/// `l`'s listed options against its row's spec; `Err` names the row when they differ.
fn listed_is_spec(l: &Listed, op: &table::Op) -> std::result::Result<(), String> {
    let spec = op.names();
    if l.opts == spec {
        return Ok(());
    }
    let (s, n, o) = (l.source.label(), l.name, &l.opts);
    Err(format!("{s}/{n}: listed {o:?}, spec {spec:?}"))
}

#[test]
fn every_ported_rows_listed_options_are_its_specs_names() {
    let mut ported = 0;
    for l in listing() {
        let Ok(op) = table::lookup(l.source, l.name) else {
            assert!(l.opts.is_empty(), "{}", l.name);
            continue;
        };
        listed_is_spec(&l, &op).unwrap();
        if let table::Kernel::Bound(b) = op.kernel {
            assert_eq!(b.spec().name, l.name);
        }
        ported += 1;
    }
    assert_eq!(ported, 87);
}

/// Planted: a listing that drops, reorders or adds an option is caught.
#[test]
fn a_listing_that_is_not_the_spec_is_caught() {
    let op = table::lookup(Source::Registry, "complex_gaussian").unwrap();
    let good = || {
        let mut all = listing().into_iter();
        all.find(|l| l.name == "complex_gaussian").unwrap()
    };
    assert_eq!(listed_is_spec(&good(), &op), Ok(()));
    let (mut dropped, mut swapped, mut added) = (good(), good(), good());
    dropped.opts.pop();
    swapped.opts.reverse();
    added.opts.push("sigma");
    for bad in [dropped, swapped, added] {
        assert!(listed_is_spec(&bad, &op).is_err(), "{:?}", bad.opts);
    }
}

#[test]
fn the_default_and_a_given_option_and_a_bool_bind_as_before() {
    let default = complex(coil_miscal(&[]).unwrap());
    let given = complex(coil_miscal(&num("max_relative_error", Meta::Float(1.0))).unwrap());
    assert_eq!(default, given);
    let as_int = complex(coil_miscal(&num("max_relative_error", Meta::Int(1))).unwrap());
    let as_bool = complex(coil_miscal(&num("max_relative_error", Meta::Bool(true))).unwrap());
    assert_eq!((&default, &default), (&as_int, &as_bool));
    let other = complex(coil_miscal(&num("max_relative_error", Meta::Float(0.5))).unwrap());
    assert_ne!(default, other);
}

#[test]
fn a_value_of_the_wrong_type_is_a_type_error_naming_the_option() {
    let e = coil_miscal(&num("max_relative_error", Meta::Str("a".into())))
        .err()
        .expect("refused");
    let want = r#"option "max_relative_error" must be a number, got Str("a")"#;
    assert!(matches!(&e, Error::Type(m) if m == want), "{e}");
}

/// The one spec every read kind below binds to.
static KINDS: Spec = spec!("kinds", ["k"]);

/// `read` on option `k` given as `v`, as the error the caller sees.
fn refused<T: std::fmt::Debug>(
    v: &Meta,
    read: impl Fn(&Args<'_>) -> std::result::Result<T, Refusal>,
) -> Error {
    let given = vec![("k".to_owned(), v.clone())];
    let a = Args::new(&KINDS, &given).expect("binds");
    Error::from(read(&a).expect_err("refused"))
}

/// Each read kind refuses a wrong value with the text the retired `Ctx` reader gave, pinned.
#[test]
fn every_read_kind_keeps_the_retired_readers_text() {
    let cases: [(&str, Meta, Error, &str); 6] = [
        (
            "a number",
            Meta::Str("x".into()),
            refused(&Meta::Str("x".into()), |a| a.opt("k", 1.0)),
            r#"option "k" must be a number, got Str("x")"#,
        ),
        (
            "a number",
            Meta::Str("x".into()),
            refused(&Meta::Str("x".into()), |a| a.opt_nullable("k")),
            r#"option "k" must be a number, got Str("x")"#,
        ),
        (
            "a string",
            Meta::Float(1.0),
            refused(&Meta::Float(1.0), |a| a.opt_str("k", "d").map(str::len)),
            r#"option "k" must be a string, got Num(1.0)"#,
        ),
        (
            "a string",
            Meta::Int(2),
            refused(&Meta::Int(2), |a| a.opt_name("k", "d").map(str::len)),
            r#"option "k" must be a string, got Int(2)"#,
        ),
        (
            "a non-negative integer or None",
            Meta::Float(1.5),
            refused(&Meta::Float(1.5), |a| a.opt_count("k")),
            r#"option "k" must be a non-negative integer or None, got Num(1.5)"#,
        ),
        (
            "a number",
            Meta::Tuple(vec![Meta::Float(1.0), Meta::Int(2)]),
            refused(&Meta::Tuple(vec![Meta::Float(1.0), Meta::Int(2)]), |a| {
                a.opt_given("k")
            }),
            r#"option "k" must be a number, got List([Num(1.0), Int(2)])"#,
        ),
    ];
    for (want, v, new, text) in cases {
        assert!(text.contains(want), "{v:?}");
        assert!(matches!(&new, Error::Type(m) if m == text), "{new}");
    }
}

/// The int read hands back the value it refuses; its `repr` is the one the owners' texts quote.
#[test]
fn the_int_read_hands_back_the_value_the_owners_text_quotes() {
    for (v, shown, debugged) in [
        (Meta::Float(2.5), "2.5", "Num(2.5)"),
        (Meta::Float(3.0), "3.0", "Num(3.0)"),
        (Meta::Str("x".into()), "'x'", r#"Str("x")"#),
        (Meta::None, "None", "Null"),
        (
            Meta::Tuple(vec![Meta::Int(1), Meta::Bool(true)]),
            "(1, True)",
            "List([Int(1), Bool(true)])",
        ),
    ] {
        let given = vec![("k".to_owned(), v.clone())];
        let a = Args::new(&KINDS, &given).expect("binds");
        let bad = a.opt_int("k", 7).expect("read").expect_err("not an int");
        assert_eq!(op_read::retired_repr(&bad), shown);
        assert_eq!(op_read::debug(&bad), debugged);
    }
    let given = vec![("k".to_owned(), Meta::Bool(true))];
    let a = Args::new(&KINDS, &given).expect("binds");
    assert_eq!(a.opt_int("k", 7).expect("read"), Ok(1));
}

/// Planted: a wrong-typed twin level is refused by the stage that reads it and by no other, so an
/// eager `Levels::read` turns the first half red.
#[test]
fn a_wrong_typed_twin_level_is_refused_only_by_its_stage() {
    let (x, bad) = (x(), num("b0_strength", Meta::Str("x".into())));
    let twin = |axis| {
        let d = Draws::default();
        run(
            Source::Twin,
            axis,
            [2, 1, 4, 4],
            0.5,
            Data::Complex(&x),
            &bad,
            &d,
            1,
        )
    };
    assert!(
        twin("noise").is_ok(),
        "no stage of the chain reads b0_strength"
    );
    let e = twin("b0").err().expect("b0 reads b0_strength");
    let want = r#"option "b0_strength" must be a number, got Str("x")"#;
    assert!(matches!(&e, Error::Type(m) if m == want), "{e}");
}

#[test]
fn an_unknown_option_keeps_the_owners_text() {
    let e = coil_miscal(&num("sigma", Meta::Float(1.0)))
        .err()
        .expect("refused");
    let want =
        r#"axis "coil_miscal" rejects axis_kwargs ["sigma"]: unexpected keyword argument "sigma""#;
    assert!(matches!(&e, Error::Type(m) if m == want), "{e}");
}

/// A planted op whose read skips a declared option.
struct Skips;

impl OpSpec for Skips {
    const SPEC: Spec = spec!("skips", ["read", "skipped"]);

    fn read(a: &Args<'_>) -> std::result::Result<Self, Refusal> {
        a.number_or_bool("read")?;
        Ok(Skips)
    }
}

#[test]
fn an_option_given_and_not_read_is_refused() {
    static SPEC: Spec = Skips::SPEC;
    let opts = vec![
        ("read".to_owned(), Meta::Float(1.0)),
        ("skipped".to_owned(), Meta::Float(2.0)),
    ];
    let e = bind(&SPEC, &opts, Skips::read).err().expect("refused");
    assert_eq!(e.to_string(), "skips option skipped was given and not read");
    assert!(bind(&SPEC, &opts[..1], Skips::read).is_ok());
}
