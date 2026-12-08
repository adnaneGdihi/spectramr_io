//! Every `StageKind` has a match arm in the seven `py/classes/stage_args*` build files. The chain
//! falls through with `_ =>`, so a variant with no arm compiles and only fails at run time.

use super::stage_kinds::STAGES;

const KINDS: &str = include_str!("stage_kinds.rs");
const BUILD_FILES: [&str; 7] = [
    include_str!("../py/classes/stage_args.rs"),
    include_str!("../py/classes/stage_args_spatial.rs"),
    include_str!("../py/classes/stage_args_project.rs"),
    include_str!("../py/classes/stage_args_project_b.rs"),
    include_str!("../py/classes/stage_args_project_c.rs"),
    include_str!("../py/classes/stage_args_project_d.rs"),
    include_str!("../py/classes/stage_args_project_e.rs"),
];

/// The variant names inside `pub enum StageKind { .. }`.
fn variants(src: &str) -> Vec<String> {
    let body = src.split("pub enum StageKind {").nth(1).expect("the enum");
    let body = body.split('}').next().expect("the enum body");
    body.split(',')
        .map(|v| v.trim().to_owned())
        .filter(|v| !v.is_empty())
        .collect()
}

/// Whether `K::name` stands in a match-arm position: followed by `=>`, `|` or a guard.
fn has_arm(src: &str, name: &str) -> bool {
    let key = format!("K::{name}");
    src.match_indices(&key).any(|(i, _)| {
        let rest = &src[i + key.len()..];
        if rest.starts_with(|c: char| c.is_alphanumeric() || c == '_') {
            return false;
        }
        let rest = rest.trim_start();
        rest.starts_with("=>")
            || rest.starts_with("if ")
            || (rest.starts_with('|') && !rest.starts_with("||"))
    })
}

fn without_an_arm(names: &[String], files: &[&str]) -> Vec<String> {
    let all = files.join("\n");
    names
        .iter()
        .filter(|n| !has_arm(&all, n))
        .cloned()
        .collect()
}

#[test]
fn every_stage_kind_has_an_arm_in_the_build_files() {
    let names = variants(KINDS);
    assert!(names.len() > 70, "parsed {} variants", names.len());
    assert_eq!(without_an_arm(&names, &BUILD_FILES), Vec::<String>::new());
}

#[test]
fn every_stage_kind_is_named_by_a_stage_row() {
    for v in variants(KINDS) {
        assert!(
            STAGES.iter().any(|(_, k, _)| format!("{k:?}") == v),
            "{v} has no STAGES row"
        );
    }
}

#[test]
fn a_new_variant_with_no_arm_turns_the_check_red() {
    let mut names = variants(KINDS);
    names.push("ANewKindNobodyBuilds".to_owned());
    assert_eq!(
        without_an_arm(&names, &BUILD_FILES),
        vec!["ANewKindNobodyBuilds".to_owned()]
    );
}

#[test]
fn only_a_match_arm_counts_as_an_arm() {
    let names = ["Foo".to_owned()];
    for arm in [
        "K::Foo => 1,",
        "K::Bar\n | K::Foo => 1,",
        "K::Foo | K::Bar => 1,",
    ] {
        assert!(without_an_arm(&names, &[arm]).is_empty(), "{arm}");
    }
    for not_arm in ["if sk == K::Foo {", "K::FooBar => 1,", "let k = K::Foo;"] {
        assert_eq!(without_an_arm(&names, &[not_arm]), names, "{not_arm}");
    }
}
