//! The list builders: what they build, and every refusal planted.

use super::super::core::py_json::{Value, parse as json};
use super::model::parse;
use super::profile::profile_for;
use super::scan::{from_files, from_pairs};
use super::tests::{Tmp, WHEN};
use super::write::manifest_text;

fn rows(text: &str) -> Vec<Value> {
    let Value::Arr(a) = json(text).unwrap() else {
        unreachable!()
    };
    a
}

fn tree() -> Tmp {
    let t = Tmp::new();
    for f in ["a/in1.nii", "a/in2.nii", "b/t1.nii", "b/t2.nii"] {
        t.touch(f, f.as_bytes());
    }
    t
}

const FILES: &str = r#"[
 {"path": "a/in1.nii", "subject_id": "s1", "contrast": "T1w_64mT", "site": "x", "split_hint": "train"},
 {"path": "a/in2.nii", "subject_id": "s2", "contrast": "T1w_64mT", "id": "second", "field_strength": 0.064}]"#;

const PAIRS: &str = r#"[
 {"path": "a/in1.nii", "subject_id": "s1", "contrast": "T1w_64mT", "target_path": "b/t1.nii",
  "target_contrast": "acq-highres_T1w_3T", "pairing_status": "paired"},
 {"path": "a/in2.nii", "subject_id": "s2", "contrast": "T2w_64mT", "target_path": "b/t2.nii",
  "target_contrast": "acq-highres_T2w_3T", "pairing_status": "paired"}]"#;

fn files_err(t: &Tmp, text: &str) -> String {
    from_files(
        &t.0,
        profile_for("flat_nifti").unwrap(),
        rows(text),
        WHEN,
        false,
    )
    .expect_err("refused")
    .to_string()
}

fn pairs_err(t: &Tmp, text: &str) -> String {
    from_pairs(
        &t.0,
        profile_for("ulf_paired_64mt_3t").unwrap(),
        rows(text),
        WHEN,
        false,
    )
    .expect_err("refused")
    .to_string()
}

#[test]
fn a_file_list_builds_a_manifest_the_reader_accepts() {
    let t = tree();
    let m = from_files(
        &t.0,
        profile_for("flat_nifti").unwrap(),
        rows(FILES),
        WHEN,
        false,
    )
    .unwrap();
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| (r.id.as_str(), r.size_bytes))
        .collect();
    assert_eq!(got, [("a/in1.nii", 9), ("second", 9)]);
    assert_eq!(m.records[1].field_strength, Some(0.064));
    let text = manifest_text(&m).unwrap();
    assert_eq!(parse(&text, "m.json").unwrap(), m);
    let again = from_files(
        &t.0,
        profile_for("flat_nifti").unwrap(),
        rows(FILES),
        WHEN,
        false,
    )
    .unwrap();
    assert_eq!(
        manifest_text(&again).unwrap(),
        text,
        "same list, same bytes"
    );
}

#[test]
fn pairs_carry_their_targets_and_the_table_digest_of_a_scan() {
    let t = tree();
    let m = from_pairs(
        &t.0,
        profile_for("ulf_paired_64mt_3t").unwrap(),
        rows(PAIRS),
        WHEN,
        true,
    )
    .unwrap();
    assert_eq!(m.data_root, "");
    assert_eq!(m.records[0].target_path.as_deref(), Some("b/t1.nii"));
    assert_eq!(m.records[1].pairing_status.as_deref(), Some("paired"));
    assert_eq!(parse(&manifest_text(&m).unwrap(), "m.json").unwrap(), m);
}

#[test]
fn a_file_list_refuses_unknown_keys_and_declared_measurements() {
    let t = tree();
    let one = |extra: &str| {
        format!(r#"[{{"path": "a/in1.nii", "subject_id": "s1", "contrast": "c"{extra}}}]"#)
    };
    let e = files_err(&t, &one(r#", "colour": "red""#));
    assert!(e.contains("records[0]") && e.contains("colour"), "{e}");
    for k in ["size_bytes", "mtime_ns"] {
        let e = files_err(&t, &one(&format!(r#", "{k}": 3"#)));
        assert!(e.contains(k) && e.contains("measured"), "{e}");
    }
    for k in ["target_path", "target_contrast", "pairing_status"] {
        let e = files_err(&t, &one(&format!(r#", "{k}": "x""#)));
        assert!(e.contains(k) && e.contains("no targets"), "{e}");
    }
}

#[test]
fn a_file_list_refuses_duplicate_ids_missing_files_and_bad_rows() {
    let t = tree();
    let dup = r#"[{"path": "a/in1.nii", "subject_id": "s1", "contrast": "c"},
                  {"path": "a/in1.nii", "subject_id": "s2", "contrast": "c"}]"#;
    assert!(files_err(&t, dup).contains("duplicate record id \"a/in1.nii\""));
    let ids = r#"[{"path": "a/in1.nii", "id": "k", "subject_id": "s1", "contrast": "c"},
                  {"path": "a/in2.nii", "id": "k", "subject_id": "s2", "contrast": "c"}]"#;
    assert!(files_err(&t, ids).contains("duplicate record id \"k\""));
    let gone = r#"[{"path": "a/none.nii", "subject_id": "s1", "contrast": "c"}]"#;
    assert!(files_err(&t, gone).contains("none.nii"));
    let up = r#"[{"path": "../x.nii", "subject_id": "s1", "contrast": "c"}]"#;
    assert!(files_err(&t, up).contains("escapes data_root"));
    let zip = r#"[{"path": "a/in1.zip", "subject_id": "s1", "contrast": "c"}]"#;
    assert!(files_err(&t, zip).contains("zip"));
    let missing = r#"[{"path": "a/in1.nii", "contrast": "c"}]"#;
    assert!(files_err(&t, missing).contains("subject_id"));
    assert!(files_err(&t, "[]").contains("at least one row"));
    assert!(files_err(&t, "[3]").contains("expected an object"));
    let hint =
        r#"[{"path": "a/in1.nii", "subject_id": "s", "contrast": "c", "split_hint": "dev"}]"#;
    assert!(files_err(&t, hint).contains("split_hint"));
    let e = from_files(
        &t.0.join("absent"),
        profile_for("flat_nifti").unwrap(),
        rows(FILES),
        WHEN,
        false,
    )
    .expect_err("refused")
    .to_string();
    assert!(e.contains("does not exist"), "{e}");
}

#[test]
fn pairs_refuse_duplicate_targets_self_pairs_and_incomplete_rows() {
    let t = tree();
    let row = |p: &str, t: &str, extra: &str| {
        format!(
            r#"{{"path": "{p}", "subject_id": "s", "contrast": "T1w_64mT", "target_path": "{t}",
                "target_contrast": "acq-highres_T1w_3T", "pairing_status": "paired"{extra}}}"#
        )
    };
    let twice = format!(
        "[{}, {}]",
        row("a/in1.nii", "b/t1.nii", ""),
        row("a/in2.nii", "b/t1.nii", "")
    );
    let e = pairs_err(&t, &twice);
    assert!(
        e.contains("already the target") && e.contains("b/t1.nii"),
        "{e}"
    );
    let ids = format!(
        "[{}, {}]",
        row("a/in1.nii", "b/t1.nii", r#", "id": "k""#),
        row("a/in2.nii", "b/t2.nii", r#", "id": "k""#)
    );
    assert!(pairs_err(&t, &ids).contains("duplicate record id \"k\""));
    let own = format!("[{}]", row("a/in1.nii", "a/in1.nii", ""));
    assert!(pairs_err(&t, &own).contains("the input itself"));
    let gone = format!("[{}]", row("a/in1.nii", "b/none.nii", ""));
    assert!(pairs_err(&t, &gone).contains("none.nii"));
    let e = pairs_err(
        &t,
        &format!("[{}]", row("a/in1.nii", "b/t1.nii", r#", "colour": 1"#)),
    );
    assert!(e.contains("colour"), "{e}");
    for k in ["target_path", "target_contrast", "pairing_status"] {
        let r = row("a/in1.nii", "b/t1.nii", "");
        let cut = r.replace(&format!("\"{k}\""), "\"x_key\"");
        let e = pairs_err(&t, &format!("[{cut}]"));
        assert!(e.contains(k) && e.contains("a pair names it"), "{e}");
    }
}

#[test]
fn a_declared_pairing_restricts_status_and_contrasts() {
    let t = tree();
    let bad_status = PAIRS.replace(r#""paired"}"#, r#""maybe"}"#);
    assert!(pairs_err(&t, &bad_status).contains("\"maybe\" is not one of"));
    let crossed = PAIRS.replace("acq-highres_T1w_3T", "acq-highres_T2w_3T");
    let e = pairs_err(&t, &crossed);
    assert!(e.contains("does not pair with \"T1w_64mT\""), "{e}");
}
