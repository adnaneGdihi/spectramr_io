//! The resource channel refuses what the value channel refuses, by option name.

use super::super::super::core::refusal::Refusal;
use super::super::array::Array;
use super::super::subject::Meta;
use super::{Args, Opt, Res, Spec, Ty};
use std::sync::Arc;

static SPEC: Spec = Spec {
    name: "Probe",
    options: &[
        Opt::optional("mask", Ty::Array),
        Opt::required("core", Ty::Core),
        Opt::optional("scale", Ty::Float),
    ],
};

fn tensor() -> Res {
    Res::Array(Array::from_cow::<u8>(&[2], vec![1u8, 0].into()).unwrap())
}

fn core() -> Res {
    Res::Core(Arc::new(7_u32))
}

fn text(r: Result<Args<'_>, Refusal>) -> String {
    r.unwrap_err().to_string()
}

#[test]
fn a_resource_is_read_by_its_type_and_a_core_by_the_type_it_was_built_as() {
    let res = vec![("mask".to_owned(), tensor()), ("core".to_owned(), core())];
    let a = Args::with_resources(&SPEC, &[], &res).unwrap();
    assert_eq!(a.array("mask").unwrap().unwrap().shape(), &[2]);
    assert_eq!(*a.core::<u32>("core").unwrap().unwrap(), 7);
    let wrong = a.core::<f64>("core").unwrap_err().to_string();
    assert!(wrong.contains("core") && wrong.contains("f64"), "{wrong}");
    a.finish().unwrap();
}

#[test]
fn an_unknown_missing_repeated_or_mistyped_resource_is_refused_by_name() {
    let one = |k: &str, r| vec![(k.to_owned(), r)];
    assert!(text(Args::with_resources(&SPEC, &[], &one("nope", core()))).contains("nope"));
    assert!(text(Args::with_resources(&SPEC, &[], &[])).contains("core is required"));
    let twice = vec![("core".to_owned(), core()), ("core".to_owned(), core())];
    assert!(text(Args::with_resources(&SPEC, &[], &twice)).contains("core is given twice"));
    let wrong = vec![("core".to_owned(), tensor())];
    assert!(text(Args::with_resources(&SPEC, &[], &wrong)).contains("a core handle"));
    let both = [("core".to_owned(), Meta::Int(1))];
    assert!(text(Args::with_resources(&SPEC, &both, &one("core", core()))).contains("given twice"));
}

#[test]
fn a_resource_nobody_read_is_refused_and_an_optional_one_may_be_absent() {
    let res = vec![("mask".to_owned(), tensor()), ("core".to_owned(), core())];
    let a = Args::with_resources(&SPEC, &[], &res).unwrap();
    a.core::<u32>("core").unwrap();
    assert!(
        a.finish()
            .unwrap_err()
            .to_string()
            .contains("mask was given and not read")
    );
    let only = vec![("core".to_owned(), core())];
    let a = Args::with_resources(&SPEC, &[], &only).unwrap();
    assert!(a.array("mask").unwrap().is_none());
    assert!(a.array("scale").is_err(), "a value option is not a tensor");
}
