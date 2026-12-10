//! The `volume` members M9b-2 adds (`frames`, `fmri`, `unpaired`): each old name builds its
//! member and serves the bytes the kind serves with the member given; an option of another member
//! and a missing member option are refused under both names.

use super::super::core::error::Error;
use super::super::sample::Meta;
use super::family;
use super::index::Entry;
use super::item::Item;
use super::sources;
use super::tests_files::{index, item, nifti, no_scope, scratch};

fn given(items: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    let mut all: Vec<(String, Meta)> = items
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    all.push(("precision".into(), Meta::Str("single".into())));
    all.push(("compute".into(), Meta::None));
    all
}

fn frames() -> Vec<(String, Meta)> {
    given(&[
        ("frame_axis", Meta::Int(3)),
        ("total_frames", Meta::None),
        ("target_source", Meta::Str("self".into())),
    ])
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

fn bytes(it: &Item) -> Vec<(String, Vec<u8>)> {
    let mut out = vec![(format!("{:?}|{:?}", it.order, it.notes), Vec::new())];
    for k in &it.order {
        let b = match (it.subject.image(k), it.subject.array(k)) {
            (Ok(im), _) => im.data().bytes().to_vec(),
            (_, Some((a, _))) => a.bytes().to_vec(),
            _ => format!("{:?}", it.subject.get(k)).into_bytes(),
        };
        out.push((k.clone(), b));
    }
    out
}

#[test]
fn cine_and_fmri_volume_serve_the_bytes_of_their_members() {
    let dir = scratch("kinds_volume_items");
    let p = nifti(&dir.join("c.nii"), &[3, 4, 2, 5], &|i| {
        (i[0] * 11 + i[1] * 5 + i[2] * 3 + i[3]) as f32 - 7.25
    });
    let ts = Meta::List([2, 4, 3, 6].map(Meta::Int).to_vec());
    let fit = given(&[("target_shape", ts)]);
    for (old, member, options) in [
        ("cine", "frames", frames()),
        ("fmri_volume", "fmri", given(&[])),
        ("fmri_volume", "fmri", fit),
    ] {
        let e = Entry::new(p.clone(), None);
        let old_idx = index(old, options.clone(), vec![e.clone()]);
        let kind_idx = index("volume", layout(member, options), vec![e]);
        let x = bytes(&item(&old_idx, 0, &no_scope()).unwrap());
        let y = bytes(&item(&kind_idx, 0, &no_scope()).unwrap());
        assert_eq!(x, y, "{old} vs volume:{member}");
    }
}

#[test]
fn the_fit_is_a_head_of_member_fmri_only() {
    let stages = |name: &str| -> Vec<&str> {
        sources::head(name)
            .unwrap()
            .iter()
            .map(|h| h.stage)
            .collect()
    };
    assert_eq!(stages("fmri_volume"), ["CentredFit"]);
    assert!(stages("cine").is_empty() && stages("unpaired_domain").is_empty());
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
    let o = given(&[("max_skip_attempts", Meta::Int(3))]);
    let text = value_error("fmri_volume", &o);
    assert!(
        text.contains(r#"fmri_volume has no option "max_skip_attempts""#),
        "{text}"
    );
}

#[test]
fn a_missing_member_option_is_refused_under_the_old_name_and_the_kind() {
    let text = value_error("cine", &given(&[("total_frames", Meta::None)]));
    assert!(
        text.contains("cine option frame_axis is required and was not given"),
        "{text}"
    );
    let text = value_error("volume", &layout("unpaired", given(&[])));
    assert!(
        text.contains("volume option max_skip_attempts is required"),
        "{text}"
    );
    let text = value_error("unpaired_domain", &given(&[]));
    assert!(
        text.contains("unpaired_domain option max_skip_attempts is required"),
        "{text}"
    );
}

/// Declared text move (M9b-2): with a kind option and a member option both missing, the kind's
/// option is named first; the old `cine` spec named `frame_axis`, its first option.
#[test]
fn a_missing_kind_option_is_named_before_a_missing_member_option() {
    let text = value_error("cine", &[("compute".to_owned(), Meta::None)]);
    assert!(
        text.contains("cine option precision is required and was not given"),
        "{text}"
    );
}
