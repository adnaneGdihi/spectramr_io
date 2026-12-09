//! The stage table's names are unique, its specs carry their row's name, and an alias
//! resolves to its class's row and build.

use super::*;

fn every_name() -> impl Iterator<Item = &'static str> {
    STAGES
        .iter()
        .map(|r| r.name)
        .chain(ALIASES.map(|(a, _)| a))
        .chain(TREES)
        .chain(PYTHON_STEPS)
}

#[test]
fn names_are_unique_and_disjoint_from_trees_and_python_steps() {
    assert_eq!(repeated(every_name()), None);
    assert_eq!(checked("CoilDropout"), Some(StageKind::CoilDropout));
    assert!(
        row("coil_whitening").is_none(),
        "a deleted alias is no stage name"
    );
    assert_eq!(
        lookup("svd_coil_compression"),
        Some(StageKind::SVDCoilCompressionOnInput)
    );
    assert_eq!(lookup("Compose"), None);
}

#[test]
fn a_planted_repeat_is_named() {
    let planted = every_name().chain(["Gamma"]);
    assert_eq!(repeated(planted), Some("Gamma"));
    assert_eq!(repeated(["a", "b", "a"]), Some("a"));
    assert_eq!(repeated(["a", "b"]), None);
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
    let built: Vec<_> = STAGES.iter().filter(|r| r.build.is_some()).collect();
    assert!(built.iter().any(|r| r.spec.is_none()));
    assert!(built.iter().any(|r| r.spec.is_some()));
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

/// The aliases whose class has no row with a build.
fn unbuilt<'a>(aliases: &[(&'a str, &str)]) -> Vec<&'a str> {
    aliases
        .iter()
        .filter(|(_, class)| row(class).is_none_or(|r| r.build.is_none()))
        .map(|(alias, _)| *alias)
        .collect()
}

#[test]
fn an_alias_resolves_to_its_class_row_and_its_build() {
    assert_eq!(unbuilt(&ALIASES), Vec::<&str>::new());
    for (alias, class) in ALIASES {
        assert!(
            std::ptr::eq(row(alias).unwrap(), row(class).unwrap()),
            "{alias}"
        );
    }
}

#[test]
fn an_alias_to_a_missing_or_unbuilt_class_turns_the_check_red() {
    let planted = [
        ("to_nothing", "NoSuchClass"),
        ("to_unbuilt", "NonCartesianSimulationTransform"),
    ];
    assert_eq!(unbuilt(&planted), vec!["to_nothing", "to_unbuilt"]);
}
