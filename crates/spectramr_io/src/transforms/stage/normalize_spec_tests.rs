//! The normalisation rows take the mask tensors as a resource: a masking method without them is a
//! Python step, a mask tensor the spec does not declare is refused, and masks nobody read are
//! refused by name.

use super::super::super::super::core::refusal::Refusal;
use super::super::super::super::sample::args::{Args, Res};
use super::super::super::super::sample::array::Array;
use super::super::super::super::sample::subject::Meta;
use super::super::super::stage_kinds::row;

fn mask() -> Res {
    Res::Arrays(vec![(
        "t1".into(),
        Array::from_cow::<u8>(&[1, 2, 2, 1], vec![1u8; 4].into()).unwrap(),
    )])
}

fn build(masked: bool, res: Vec<(String, Res)>) -> Result<(), Refusal> {
    let b = row("ZNormalization")
        .map(|r| &r.build)
        .expect("a built row");
    let given = vec![
        ("masked".to_owned(), Meta::Bool(masked)),
        ("include".to_owned(), Meta::None),
        ("exclude".to_owned(), Meta::None),
    ];
    let args = Args::with_resources(b.spec, &given, &res)?;
    let built = (b.make)(&args).map(|_| ());
    built.and_then(|()| args.finish())
}

#[test]
fn masks_given_or_not_needed_build_and_a_masking_method_without_them_is_python() {
    assert!(build(false, vec![]).is_ok());
    assert!(build(true, vec![("masks".into(), mask())]).is_ok());
    assert!(
        matches!(build(true, vec![]), Err(Refusal::NeedsPython { kind }) if kind == "ZNormalization")
    );
}

#[test]
fn a_resource_of_the_wrong_type_or_name_is_refused_by_option_name() {
    let one = Res::Array(Array::from_cow::<u8>(&[1], vec![1u8].into()).unwrap());
    let wrong = build(false, vec![("masks".into(), one.clone())])
        .unwrap_err()
        .to_string();
    assert!(
        wrong.contains("masks") && wrong.contains("map of tensor resources"),
        "{wrong}"
    );
    let unknown = build(false, vec![("weights".into(), one)])
        .unwrap_err()
        .to_string();
    assert!(unknown.contains("weights"), "{unknown}");
}

#[test]
fn masks_a_build_never_reads_are_refused_by_name() {
    let b = row("ZNormalization").map(|r| &r.build).unwrap();
    let given = vec![
        ("masked".to_owned(), Meta::Bool(false)),
        ("include".to_owned(), Meta::None),
        ("exclude".to_owned(), Meta::None),
    ];
    let res = vec![("masks".to_owned(), mask())];
    let args = Args::with_resources(b.spec, &given, &res).unwrap();
    args.flag("masked").unwrap();
    args.maybe_texts("include").unwrap();
    args.maybe_texts("exclude").unwrap();
    let text = args.finish().unwrap_err().to_string();
    assert!(text.contains("masks was given and not read"), "{text}");
}

fn znorm(extra: Vec<(&str, Meta)>) -> Result<(), String> {
    let b = row("ZNormalization").map(|r| &r.build).unwrap();
    let mut given = vec![
        ("masked".to_owned(), Meta::Bool(false)),
        ("include".to_owned(), Meta::None),
        ("exclude".to_owned(), Meta::None),
    ];
    given.extend(extra.into_iter().map(|(k, v)| (k.to_owned(), v)));
    let args = Args::new(b.spec, &given).map_err(|e| e.to_string())?;
    let built = (b.make)(&args).map(|_| ());
    built
        .and_then(|()| args.finish())
        .map_err(|e| e.to_string())
}

#[test]
fn zero_std_takes_eps_only_under_add_eps() {
    let rule = |r: &str| ("zero_std", Meta::Str(r.into()));
    let eps = |v| ("eps", Meta::Float(v));
    assert!(znorm(vec![]).is_ok());
    assert!(znorm(vec![rule("refuse")]).is_ok());
    assert!(znorm(vec![rule("add_eps"), eps(1e-8)]).is_ok());
    for (given, want) in [
        (vec![rule("raise")], "zero_std"),
        (vec![rule("add_eps")], "needs eps"),
        (vec![eps(1e-8)], "only with zero_std"),
        (vec![rule("add_eps"), eps(0.0)], "positive float32"),
        (vec![rule("add_eps"), eps(1e-60)], "positive float32"),
        (vec![rule("add_eps"), eps(f64::NAN)], "positive float32"),
    ] {
        let text = znorm(given).unwrap_err();
        assert!(text.contains(want), "{text}");
    }
}
