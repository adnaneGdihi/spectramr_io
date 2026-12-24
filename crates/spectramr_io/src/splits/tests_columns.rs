//! `Columns::from_source` (the manifest path) against the column loop of `py/splits.rs`
//! (`split_records`, mirrored by `dict_loop`): equal on every shape both accept, divergent on
//! the two inputs the bindings must keep rejecting, which is why the loops are not merged.

use super::identity::{Columns, KEY_NAMES, resolve_all};
use super::naming::Naming;

type Col<'a> = Vec<Option<&'a str>>;

/// `py/splits.rs::table` plus its `set_len` loop: only the keys the dict names, in its order.
fn dict_loop<'a>(given: &[(&str, Col<'a>)], wanted: &[bool; 13]) -> Result<Columns<'a>, String> {
    let mut cols = Columns::default();
    for (key, col) in given {
        let slot = KEY_NAMES.iter().position(|n| n == key);
        let r = match slot.is_some_and(|s| wanted[s]) {
            true => cols.set(key, col.clone()),
            false => cols.set_len(key, col.len()),
        };
        r.map_err(|e| e.to_string())?;
    }
    Ok(cols)
}

fn source_loop<'a>(
    n: usize,
    given: &[(&str, Col<'a>)],
    wanted: &[bool; 13],
) -> Result<Columns<'a>, String> {
    Columns::from_source(n, wanted, |k| {
        given.iter().find(|(g, _)| *g == k).map(|(_, c)| c.clone())
    })
    .map_err(|e| e.to_string())
}

fn same(a: &Columns, b: &Columns) {
    assert_eq!(a.rows(), b.rows());
    for (slot, name) in KEY_NAMES.iter().enumerate() {
        assert_eq!(a.column(slot), b.column(slot), "{name}");
    }
}

fn some<'a>(v: &[&'a str]) -> Col<'a> {
    v.iter().map(|s| Some(*s)).collect()
}

fn all_wanted() -> [bool; 13] {
    [true; 13]
}

#[test]
fn both_loops_build_equal_columns_on_every_accepted_shape() {
    let shapes: Vec<Vec<(&str, Col)>> = vec![
        // unicode: the identity resolver casefolds the label, the columns keep the bytes
        vec![
            ("subject_id", some(&["Sub-É1", "sub-ß2", "ΣΊΣΥΦΟΣ"])),
            ("path", some(&["a/É.nii.gz", "b/ß.nii.gz", "c/σ.nii.gz"])),
        ],
        // missing optional columns (only a file column is given)
        vec![("path", some(&["sub-01/x.nii.gz", "sub-02/x.nii.gz"]))],
        // empty strings and absent cells
        vec![
            ("subject_id", vec![Some(""), None, Some("s3")]),
            ("path", some(&["p1", "p2", "p3"])),
            ("site", vec![Some(""), None, Some("")]),
        ],
        // mixed-case sites stay as given
        vec![
            ("path", some(&["p1", "p2", "p3"])),
            ("site", some(&["Skyra", "skyra", "SKYRA"])),
            ("split_hint", vec![Some("train"), None, Some("TEST")]),
        ],
    ];
    for given in &shapes {
        let n = given[0].1.len();
        for wanted in [all_wanted(), [false; 13], {
            let mut w = [false; 13];
            w[6] = true; // path only
            w
        }] {
            let a = dict_loop(given, &wanted).unwrap();
            let b = source_loop(n, given, &wanted).unwrap();
            same(&a, &b);
            if wanted == all_wanted() && given.iter().any(|(k, _)| *k == "path") {
                let key = |c: &Columns| resolve_all(c, Naming::default()).map(|v| format!("{v:?}"));
                assert_eq!(key(&a).ok(), key(&b).ok());
            }
        }
    }
}

#[test]
fn the_loops_diverge_on_an_unknown_key_and_on_no_column_at_all() {
    let given = [("path", some(&["p1"])), ("bogus", some(&["x"]))];
    // The binding raises on a key outside KEY_NAMES; `from_source` never asks for it.
    assert!(
        dict_loop(&given, &all_wanted())
            .err()
            .unwrap()
            .contains("bogus")
    );
    assert!(source_loop(1, &given, &all_wanted()).is_ok());
    // An empty dict leaves the record count unknown; `from_source` is handed it.
    let a = dict_loop(&[], &all_wanted()).unwrap();
    assert!(a.rows_required().is_err());
    assert_eq!(
        source_loop(4, &[], &all_wanted())
            .unwrap()
            .rows_required()
            .unwrap(),
        4
    );
}

#[test]
fn the_source_is_asked_only_for_the_columns_a_step_reads() {
    let mut wanted = [false; 13];
    wanted[0] = true;
    let mut asked = Vec::new();
    Columns::from_source(2, &wanted, |k| {
        asked.push(k.to_owned());
        Some(some(&["a", "b"]))
    })
    .unwrap();
    assert_eq!(asked, ["subject_id"]);
}
