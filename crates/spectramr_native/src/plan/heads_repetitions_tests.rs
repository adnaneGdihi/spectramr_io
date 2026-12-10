//! The single route of `m4raw_group` through its heads (M8d-3b): the declared head order is pinned
//! (registering after the target fails, laying out before it fails), one head set serves every
//! group and slice item as fresh heads do and estimates again for a rewritten file, the extras and
//! the n2n stack keep the owner's key order with no private key left, and the split targets serve
//! the measured input as the stack alone. The bytes are pinned by the M4Raw digests and the Python
//! owner's parity tests; `heads_cross_tests` pins the cross route against this one.

use super::super::datasets::family::Missing;
use super::super::datasets::index::Entry as IndexEntry;
use super::super::datasets::sources::parse_with_heads;
use super::super::sample::Meta;
use super::super::sample::subject::Entry;
use super::heads_cross_tests::{
    Arm, SHAPE, SHIFTS_T, arm, bytes, files, options, served, single, write_rep,
};
use std::path::Path;

/// `options` with each of `set` replacing its key (or added).
fn with(mut o: Vec<(String, Meta)>, set: &[(&str, Meta)]) -> Vec<(String, Meta)> {
    for (k, v) in set {
        o.retain(|(n, _)| n != k);
        o.push(((*k).to_owned(), v.clone()));
    }
    o
}

/// What the source served as the group's window for `e`, before the heads.
fn window(a: &Arm, e: &IndexEntry) -> &'static str {
    let item = a.family.item(0, e, &Err(Missing::Scope)).unwrap();
    match item.subject.get("_rep_window") {
        Some(Entry::Image(_)) => "read",
        Some(Entry::Meta(Meta::None)) => "known",
        _ => "absent",
    }
}

fn cleanup(paths: &[String]) {
    std::fs::remove_dir_all(Path::new(&paths[0]).parent().unwrap()).unwrap();
}

#[test]
fn registering_after_the_target_fails_and_layout_before_the_target_fails() {
    let paths = files("rep_order", "T1", 13);
    let e = single(&paths, &SHIFTS_T, Some(1));
    let opts = options(("phase_aligned_mean", true, "none", false), None);
    served(&arm(&opts, None), &e).unwrap();
    // `given`: register, target, pair, layout, coil head.
    let err = served(&arm(&opts, Some([0, 1])), &e).unwrap_err();
    assert!(err.contains("was served without its group"), "{err}");
    let err = served(&arm(&opts, Some([1, 3])), &e).unwrap_err();
    assert!(err.contains("none of"), "{err}");
    cleanup(&paths);
}

#[test]
fn one_head_set_serves_every_item_as_fresh_heads_do_and_a_rewritten_file_is_estimated_again() {
    let paths = files("rep_memo", "T1", 17);
    let opts = options(("phase_aligned_mean", false, "none", true), None);
    let kept = arm(&opts, None);
    for round in 0..2 {
        for slice in (0..SHAPE[0] as i64).map(Some).chain([None, None]) {
            let e = single(&paths, &SHIFTS_T, slice);
            let fresh = arm(&opts, None);
            let tag = format!("round {round} slice {slice:?}");
            let want = if slice.is_some() { "read" } else { "absent" };
            assert_eq!(
                window(&fresh, &e),
                want,
                "{tag}: a fresh head holds nothing"
            );
            if slice.is_some() && round + slice.unwrap_or(0) > 0 {
                assert_eq!(window(&kept, &e), "known", "{tag}");
            }
            let (got, fresh) = (served(&kept, &e).unwrap(), served(&fresh, &e).unwrap());
            for k in ["input", "target"] {
                assert_eq!(bytes(&got, k), bytes(&fresh, k), "{tag} {k}");
            }
            let source = got.subject.get("nex_shift_source");
            assert!(
                matches!(source, Some(Entry::Meta(Meta::Str(s))) if s == "computed"),
                "{tag}: {source:?}"
            );
        }
    }
    // A new inode under the same path, so the file identity changes whatever the clock's grain.
    let tmp = format!("{}.new", paths[1]);
    write_rep(Path::new(&tmp), 2, 31);
    std::fs::rename(&tmp, &paths[1]).unwrap();
    let e = single(&paths, &SHIFTS_T, Some(0));
    assert_eq!(window(&kept, &e), "read", "a rewritten file is a new key");
    let fresh = served(&arm(&opts, None), &e).unwrap();
    let got = served(&kept, &e).unwrap();
    assert_eq!(bytes(&got, "target"), bytes(&fresh, "target"));
    cleanup(&paths);
}

#[test]
fn the_extras_and_the_stack_keep_the_owners_order_and_no_private_key_survives() {
    let paths = files("rep_extras", "T1", 23);
    let on = Meta::Bool(true);
    for stack in [false, true] {
        for cpm in ["none", "rss"] {
            let base = options(("phase_aligned_mean", false, cpm, false), None);
            let opts = with(
                base,
                &[
                    ("emit_alternate_input", on.clone()),
                    ("emit_heldout_repetitions", on.clone()),
                    ("emit_target_alt", on.clone()),
                    ("repetition_stack", Meta::Bool(stack)),
                ],
            );
            let item = served(&arm(&opts, None), &single(&paths, &SHIFTS_T, Some(2))).unwrap();
            let tag = format!("stack={stack} {cpm}");
            let order: Vec<&str> = item.order.iter().map(String::as_str).collect();
            let head: &[&str] = if stack {
                &["input", "measured_kspace", "kspace_reps"]
            } else {
                &["input", "measured_kspace", "target", "kspace"]
            };
            let tail = [
                "input_alt",
                "heldout_a",
                "heldout_b",
                "heldout_b_present",
                "target_alt",
                "target_alt_present",
                "subject_index",
                "nex_shift_source",
                "slice_index",
            ];
            assert_eq!(order, [head, &tail[..]].concat(), "{tag}");
            let left: Vec<&str> = item.subject.keys().filter(|k| k.starts_with('_')).collect();
            assert!(left.is_empty(), "{tag}: private keys left: {left:?}");
            let flag = item.subject.get("target_alt_present");
            assert!(matches!(flag, Some(Entry::Meta(Meta::Bool(true)))), "{tag}");
            if stack && cpm == "none" {
                let [s, c, h, w] = SHAPE;
                let reps = item.subject.image("kspace_reps").unwrap();
                assert_eq!(
                    reps.shape(),
                    [2 * 3 * c, h, w, 1],
                    "{tag} ({s} slices, one served)"
                );
                let input = bytes(&item, "input");
                assert_eq!(
                    bytes(&item, "kspace_reps")[..input.len()],
                    input[..],
                    "{tag}"
                );
            }
        }
    }
    cleanup(&paths);
}

#[test]
fn a_split_target_is_refused_without_the_stack_and_with_an_extra() {
    for mode in ["r2r", "nullspace_r2r"] {
        let base = options((mode, false, "none", false), None);
        let refusal = |o: Vec<(String, Meta)>| match parse_with_heads("m4raw_repetition", &o) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{mode} accepted"),
        };
        let err = refusal(base.clone());
        assert!(err.contains("n2n_pairing 'ordered'"), "{mode}: {err}");
        for name in [
            "emit_alternate_input",
            "emit_heldout_repetitions",
            "emit_target_alt",
        ] {
            let o = with(
                base.clone(),
                &[
                    ("repetition_stack", Meta::Bool(true)),
                    (name, Meta::Bool(true)),
                ],
            );
            let err = refusal(o);
            assert!(err.contains(&format!("refuses {name}")), "{mode}: {err}");
        }
    }
}

#[test]
fn a_split_target_serves_the_measured_input_as_the_stack_alone() {
    let paths = files("rep_split", "T1", 29);
    let plain = arm(
        &options(("same_repetition", false, "none", false), None),
        None,
    );
    for mode in ["r2r", "nullspace_r2r"] {
        let opts = with(
            options((mode, false, "none", false), None),
            &[("repetition_stack", Meta::Bool(true))],
        );
        let split = arm(&opts, None);
        for slice in [Some(2), None] {
            let e = single(&paths, &SHIFTS_T, slice);
            let item = served(&split, &e).unwrap();
            for gone in ["target", "kspace", "input_measured"] {
                assert!(
                    item.subject.get(gone).is_none(),
                    "{mode} {slice:?} serves {gone}"
                );
            }
            let input = bytes(&item, "input");
            assert_eq!(
                bytes(&item, "kspace_reps"),
                input,
                "{mode} {slice:?}: one stack slot"
            );
            // The input is the acquired repetition 0, unsplit: as `same_repetition` serves it.
            let want = served(&plain, &e).unwrap();
            assert_eq!(input, bytes(&want, "input"), "{mode} {slice:?}");
        }
    }
    cleanup(&paths);
}
