//! The stage table's names are unique, its specs carry their row's name, and an alias
//! resolves to its class's row and build.

use super::*;

fn every_name() -> impl Iterator<Item = &'static str> {
    STAGES
        .iter()
        .map(|r| r.name)
        .chain(ALIASES.map(|(a, _)| a))
        .chain(TREES)
        .chain(PYTHON_STEPS.map(|s| s.0))
}

#[test]
fn names_are_unique_and_disjoint_from_trees_and_python_steps() {
    assert_eq!(repeated(every_name()), None);
    assert!(row("CoilDropout").is_some_and(|r| r.check.is_some()));
    assert!(
        row("coil_whitening").is_none(),
        "a deleted alias is no stage name"
    );
    assert!(row("Compose").is_none());
}

#[test]
fn python_steps_are_in_name_order_and_have_no_build() {
    let names = PYTHON_STEPS.map(|s| s.0);
    assert!(names.is_sorted(), "{names:?}");
    assert!(names.contains(&"CanonicalOrientation"));
    assert_eq!(without_a_build(names), names.to_vec());
}

#[test]
fn a_planted_repeat_is_named() {
    let planted = every_name().chain(["Gamma"]);
    assert_eq!(repeated(planted), Some("Gamma"));
    assert_eq!(repeated(["a", "b", "a"]), Some("a"));
    assert_eq!(repeated(["a", "b"]), None);
}

#[test]
fn resize_lists_the_options_a_declared_entry_gives() {
    let names = row("Resize").and_then(|r| r.spec).map(|s| s.names());
    let declared = ["target_shape", "image_interpolation", "label_interpolation"];
    assert_eq!(names, Some(declared.to_vec()));
}

#[test]
fn a_spec_carries_the_name_of_its_row() {
    for r in STAGES.iter().filter_map(|r| r.spec.map(|s| (r.name, s))) {
        assert_eq!(r.0, r.1.name);
        assert_eq!(repeated(r.1.names()), None, "{} repeats an option", r.0);
    }
}

#[test]
fn a_unit_row_lists_no_options_and_a_built_row_lists_its_spec() {
    assert!(STAGES.iter().any(|r| r.spec.is_none()));
    assert!(STAGES.iter().any(|r| r.spec.is_some()));
}

#[test]
fn a_stage_that_reads_no_option_refuses_one_that_is_given() {
    let given = [(
        "probability".to_owned(),
        super::super::super::sample::subject::Meta::Float(0.5),
    )];
    let r = Args::new(&NO_OPTIONS, &given).expect_err("an option nothing reads");
    assert!(r.to_string().contains("probability"), "{r}");
}

/// The names among `names` no row serves; a row always carries its build.
fn without_a_build<'a>(names: impl IntoIterator<Item = &'a str>) -> Vec<&'a str> {
    names.into_iter().filter(|n| row(n).is_none()).collect()
}

#[test]
fn every_listed_stage_and_alias_resolves_to_a_build() {
    let listed = STAGES.iter().map(|r| r.name).chain(ALIASES.map(|(a, _)| a));
    assert_eq!(without_a_build(listed), Vec::<&str>::new());
    for (alias, class) in ALIASES {
        assert!(
            std::ptr::eq(row(alias).expect(alias), row(class).expect(class)),
            "{alias}"
        );
    }
}

#[test]
fn a_name_with_no_build_turns_the_check_red() {
    let planted = ["NoSuchClass", "Compose", "Lambda"];
    assert_eq!(without_a_build(planted), planted.to_vec());
}
