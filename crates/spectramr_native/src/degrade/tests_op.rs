//! The one option reader for degradations (`op.rs`), each rule with a planted violation.

use super::super::core::error::Error;
use super::super::core::refusal::Refusal;
use super::super::sample::args::{Args, Spec};
use super::op::{OpSpec, bind, spec};
use super::tests::run;
use super::*;

fn num(k: &str, v: Opt) -> Vec<(String, Opt)> {
    vec![(k.to_owned(), v)]
}

fn x() -> Vec<C32> {
    (0..32).map(|i| C32::new(i as f32 * 0.1, 0.5)).collect()
}

fn coil_miscal(opts: &[(String, Opt)]) -> Result<Data<'static>> {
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

#[test]
fn a_bound_ops_listed_options_are_its_spec() {
    for name in names(Source::Registry) {
        if let Ok(op) = table::lookup(Source::Registry, name)
            && let table::Kernel::Bound(op::Bound::Complex(_, spec)) = op.kernel
        {
            assert_eq!(op.opts, spec.names().as_slice(), "{name}");
            assert_eq!(spec.name, name);
        }
    }
}

#[test]
fn the_default_and_a_given_option_and_a_bool_bind_as_before() {
    let default = complex(coil_miscal(&[]).unwrap());
    let given = complex(coil_miscal(&num("max_relative_error", Opt::Num(1.0))).unwrap());
    assert_eq!(default, given);
    let as_int = complex(coil_miscal(&num("max_relative_error", Opt::Int(1))).unwrap());
    let as_bool = complex(coil_miscal(&num("max_relative_error", Opt::Bool(true))).unwrap());
    assert_eq!((&default, &default), (&as_int, &as_bool));
    let other = complex(coil_miscal(&num("max_relative_error", Opt::Num(0.5))).unwrap());
    assert_ne!(default, other);
}

#[test]
fn a_value_of_the_wrong_type_is_a_type_error_naming_the_option() {
    let e = coil_miscal(&num("max_relative_error", Opt::Str("a".into())))
        .err()
        .expect("refused");
    assert!(
        matches!(&e, Error::Type(m) if m.contains("coil_miscal option max_relative_error")),
        "{e}"
    );
}

#[test]
fn an_unknown_option_keeps_the_owners_text() {
    let e = coil_miscal(&num("sigma", Opt::Num(1.0)))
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
        ("read".to_owned(), Opt::Num(1.0)),
        ("skipped".to_owned(), Opt::Num(2.0)),
    ];
    let e = bind(&SPEC, &opts, Skips::read).err().expect("refused");
    assert_eq!(e.to_string(), "skips option skipped was given and not read");
    assert!(bind(&SPEC, &opts[..1], Skips::read).is_ok());
}
