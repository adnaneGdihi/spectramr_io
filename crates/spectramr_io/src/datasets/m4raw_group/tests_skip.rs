//! `substitute_unreadable_groups` on the M4Raw family: the owner's `__getitem__` retry, with a
//! fake item source so the probe order and the notes are the only things under test.

use super::super::super::core::error::{Error, Result};
use super::super::index::{Entry, Index};
use super::skip::{retry_step, substitute};

fn index(groups: &[(&str, Option<i64>)]) -> Index {
    let entries = groups
        .iter()
        .map(|(g, slice)| {
            let mut e = Entry::new(format!("{g}.h5"), *slice);
            e.group = g.to_string();
            e
        })
        .collect();
    Index {
        family: "m4raw_repetition".into(),
        options: Vec::new(),
        entries,
    }
}

/// Served as `(probe, notes)`; `bad` probes raise the owner's `_SkipSampleError` text.
fn run(index: &Index, i: usize, bad: &[usize]) -> Result<(usize, Vec<String>)> {
    substitute(
        index,
        i,
        |p| {
            if bad.contains(&p) {
                Err(Error::Skip(format!("group {p} unreadable")))
            } else {
                Ok((p, Vec::new()))
            }
        },
        |(p, mut notes), before| {
            notes.splice(0..0, before);
            (p, notes)
        },
    )
}

#[test]
fn an_unreadable_group_is_replaced_by_the_next_one_with_a_note_per_skip() {
    let ix = index(&[("a", None), ("b", None), ("c", None), ("d", None)]);
    let (served, notes) = run(&ix, 0, &[0, 1]).unwrap();
    assert_eq!(served, 2);
    assert_eq!(
        notes,
        vec![
            "[M4Raw] Skipping idx=0 (attempt 1/4): group 0 unreadable",
            "[M4Raw] Skipping idx=1 (attempt 2/4): group 1 unreadable",
        ]
    );
}

#[test]
fn the_probe_wraps_past_the_last_group() {
    let ix = index(&[("a", None), ("b", None), ("c", None)]);
    assert_eq!(run(&ix, 2, &[2]).unwrap().0, 0);
}

#[test]
fn every_group_unreadable_raises_the_systemic_error_after_min_five_and_len() {
    let ix = index(&[
        ("a", None),
        ("b", None),
        ("c", None),
        ("d", None),
        ("e", None),
        ("f", None),
    ]);
    let err = run(&ix, 3, &[0, 1, 2, 3, 4, 5]).unwrap_err().to_string();
    assert!(err.contains("All 5 retries exhausted for idx=3"), "{err}");
    let small = index(&[("a", None), ("b", None)]);
    let err = run(&small, 0, &[0, 1]).unwrap_err().to_string();
    assert!(err.contains("All 2 retries exhausted for idx=0"), "{err}");
}

#[test]
fn a_slice_entry_steps_over_its_whole_group() {
    let ix = index(&[
        ("a", Some(0)),
        ("a", Some(1)),
        ("a", Some(2)),
        ("b", Some(0)),
    ]);
    assert_eq!(retry_step(&ix, &ix.entries[0]), 3);
    assert_eq!(retry_step(&ix, &ix.entries[3]), 1);
    let (served, _) = run(&ix, 0, &[0, 1, 2]).unwrap();
    assert_eq!(served, 3);
}
