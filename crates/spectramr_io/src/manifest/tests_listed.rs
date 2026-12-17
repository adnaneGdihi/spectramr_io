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
    for f in ["a/in1.nii.gz", "a/in2.nii.gz", "b/t1.nii.gz", "b/t2.nii.gz"] {
        t.touch(f, f.as_bytes());
    }
    t
}

const FILES: &str = r#"[
 {"path": "a/in1.nii.gz", "subject_id": "s1", "contrast": "T1w_64mT", "site": "x", "split_hint": "train"},
 {"path": "a/in2.nii.gz", "subject_id": "s2", "contrast": "T1w_64mT", "id": "second", "field_strength": 0.064}]"#;

const PAIRS: &str = r#"[
 {"path": "a/in1.nii.gz", "subject_id": "s1", "contrast": "T1w_64mT", "target_path": "b/t1.nii.gz",
  "target_contrast": "acq-highres_T1w_3T", "pairing_status": "paired"},
 {"path": "a/in2.nii.gz", "subject_id": "s2", "contrast": "T2w_64mT", "target_path": "b/t2.nii.gz",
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
    assert_eq!(got, [("a/in1.nii.gz", 12), ("second", 12)]);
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
    assert_eq!(m.records[0].target_path.as_deref(), Some("b/t1.nii.gz"));
    assert_eq!(m.records[1].pairing_status.as_deref(), Some("paired"));
    assert_eq!(parse(&manifest_text(&m).unwrap(), "m.json").unwrap(), m);
}

#[test]
fn a_file_list_refuses_unknown_keys_and_declared_measurements() {
    let t = tree();
    let one = |extra: &str| {
        format!(r#"[{{"path": "a/in1.nii.gz", "subject_id": "s1", "contrast": "c"{extra}}}]"#)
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
    let dup = r#"[{"path": "a/in1.nii.gz", "subject_id": "s1", "contrast": "c"},
                  {"path": "a/in1.nii.gz", "subject_id": "s2", "contrast": "c"}]"#;
    assert!(files_err(&t, dup).contains("duplicate record id \"a/in1.nii.gz\""));
    let ids = r#"[{"path": "a/in1.nii.gz", "id": "k", "subject_id": "s1", "contrast": "c"},
                  {"path": "a/in2.nii.gz", "id": "k", "subject_id": "s2", "contrast": "c"}]"#;
    assert!(files_err(&t, ids).contains("duplicate record id \"k\""));
    let gone = r#"[{"path": "a/none.nii.gz", "subject_id": "s1", "contrast": "c"}]"#;
    assert!(files_err(&t, gone).contains("none.nii.gz"));
    let up = r#"[{"path": "../x.nii.gz", "subject_id": "s1", "contrast": "c"}]"#;
    assert!(files_err(&t, up).contains("escapes data_root"));
    let zip = r#"[{"path": "a/in1.zip", "subject_id": "s1", "contrast": "c"}]"#;
    assert!(files_err(&t, zip).contains("zip"));
    let missing = r#"[{"path": "a/in1.nii.gz", "contrast": "c"}]"#;
    assert!(files_err(&t, missing).contains("subject_id"));
    assert!(files_err(&t, "[]").contains("at least one row"));
    assert!(files_err(&t, "[3]").contains("expected an object"));
    let hint =
        r#"[{"path": "a/in1.nii.gz", "subject_id": "s", "contrast": "c", "split_hint": "dev"}]"#;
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
fn pairs_share_a_target_and_refuse_self_pairs_and_incomplete_rows() {
    let t = tree();
    let row = |p: &str, t: &str, extra: &str| {
        format!(
            r#"{{"path": "{p}", "subject_id": "s", "contrast": "T1w_64mT", "target_path": "{t}",
                "target_contrast": "acq-highres_T1w_3T", "pairing_status": "paired"{extra}}}"#
        )
    };
    let twice = format!(
        "[{}, {}]",
        row("a/in1.nii.gz", "b/t1.nii.gz", ""),
        row("a/in2.nii.gz", "b/t1.nii.gz", "")
    );
    let m = from_pairs(
        &t.0,
        profile_for("ulf_paired_64mt_3t").unwrap(),
        rows(&twice),
        WHEN,
        false,
    )
    .unwrap();
    assert!(
        m.records
            .iter()
            .all(|r| r.target_path.as_deref() == Some("b/t1.nii.gz"))
    );
    let ids = format!(
        "[{}, {}]",
        row("a/in1.nii.gz", "b/t1.nii.gz", r#", "id": "k""#),
        row("a/in2.nii.gz", "b/t2.nii.gz", r#", "id": "k""#)
    );
    assert!(pairs_err(&t, &ids).contains("duplicate record id \"k\""));
    let own = format!("[{}]", row("a/in1.nii.gz", "a/in1.nii.gz", ""));
    assert!(pairs_err(&t, &own).contains("the input itself"));
    let gone = format!("[{}]", row("a/in1.nii.gz", "b/none.nii.gz", ""));
    assert!(pairs_err(&t, &gone).contains("none.nii.gz"));
    let e = pairs_err(
        &t,
        &format!(
            "[{}]",
            row("a/in1.nii.gz", "b/t1.nii.gz", r#", "colour": 1"#)
        ),
    );
    assert!(e.contains("colour"), "{e}");
    for k in ["target_path", "target_contrast", "pairing_status"] {
        let r = row("a/in1.nii.gz", "b/t1.nii.gz", "");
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

#[test]
fn a_list_refuses_a_path_outside_the_profiles_extension_set() {
    let t = tree();
    t.touch("a/in3.h5", b"x");
    t.touch("b/t3.h5", b"x");
    let f = r#"[{"path": "a/in3.h5", "subject_id": "s1", "contrast": "c"}]"#;
    let e = files_err(&t, f);
    assert!(
        e.contains("records[0].path") && e.contains("a/in3.h5"),
        "{e}"
    );
    let target = PAIRS.replace("b/t1.nii.gz", "b/t3.h5");
    let e = pairs_err(&t, &target);
    assert!(
        e.contains("records[0].target_path") && e.contains("b/t3.h5"),
        "{e}"
    );
    let upper = f.replace("a/in3.h5", "a/IN3.NII.GZ");
    t.touch("a/IN3.NII.GZ", b"x");
    let e = files_err(&t, &upper);
    assert!(
        e.contains("IN3.NII.GZ") && e.contains("no extension"),
        "{e}"
    );
}

#[test]
fn pairs_refuse_an_input_contrast_the_profile_does_not_name_and_a_wrong_target() {
    let t = tree();
    let other = PAIRS.replace("\"T1w_64mT\"", "\"PDw_64mT\"");
    let e = pairs_err(&t, &other);
    assert!(
        e.contains("records[0].contrast") && e.contains("PDw_64mT") && e.contains("input contrast"),
        "{e}"
    );
    let wrong = PAIRS.replace("acq-highres_T1w_3T", "acq-highres_T2w_3T");
    let e = pairs_err(&t, &wrong);
    assert!(
        e.contains("records[0].target_contrast") && e.contains("pairs it with"),
        "{e}"
    );
}
