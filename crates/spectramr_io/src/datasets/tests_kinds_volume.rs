//! The `volume` members M9b-2 adds (`frames`, `fmri`, `unpaired`): the member-scoped head, an
//! option of another member and a missing member option, each refused naming the kind.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::family;
use super::sources;

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut all: Vec<(String, Meta)> = items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    all.push(("precision".into(), Meta::Str("single".into())));
    all.push(("compute".into(), Meta::None));
    all
}

fn layout(member: &str, rest: Vec<(String, Meta)>) -> Vec<(String, Meta)> {
    let mut all = vec![("layout".to_owned(), Meta::Str(member.into()))];
    all.extend(rest);
    all
}

fn value_error(name: &str, options: &[(String, Meta)]) -> String {
    match family::parse(name, options).err() {
        Some(Error::Value(text)) => text,
        other => panic!("{name} {options:?}: expected a ValueError, got {other:?}"),
    }
}

#[test]
fn the_fit_is_a_head_of_member_fmri_only() {
    let stages = |member: &str| -> Vec<&str> {
        (sources::head("volume").unwrap().iter())
            .filter(|h| h.serves(Some(member)))
            .map(|h| h.stage)
            .collect()
    };
    assert_eq!(stages("fmri"), ["CentredFit"]);
    assert!(stages("frames").is_empty() && stages("unpaired").is_empty());
}

#[test]
fn an_option_of_another_member_is_refused() {
    let o = layout(
        "frames",
        given(&[("target_shape", Meta::List(vec![Meta::Int(1)]))]),
    );
    let text = value_error("volume", &o);
    assert!(
        text.contains(r#"volume has no option "target_shape""#),
        "{text}"
    );
    let o = layout("fmri", given(&[("max_skip_attempts", Meta::Int(3))]));
    let text = value_error("volume", &o);
    assert!(
        text.contains(r#"volume has no option "max_skip_attempts""#),
        "{text}"
    );
}

#[test]
fn a_missing_member_option_is_refused_naming_the_kind() {
    let o = layout("frames", given(&[("total_frames", Meta::None)]));
    let text = value_error("volume", &o);
    assert!(
        text.contains("volume option frame_axis is required and was not given"),
        "{text}"
    );
    let text = value_error("volume", &layout("unpaired", given(&[])));
    assert!(
        text.contains("volume option max_skip_attempts is required"),
        "{text}"
    );
}

/// Declared text move (M9b-2): with a kind option and a member option both missing, the kind's
/// option is named first; the old `cine` spec named `frame_axis`, its first option.
#[test]
fn a_missing_kind_option_is_named_before_a_missing_member_option() {
    let o = layout("frames", vec![("compute".to_owned(), Meta::None)]);
    let text = value_error("volume", &o);
    assert!(
        text.contains("volume option precision is required and was not given"),
        "{text}"
    );
}
