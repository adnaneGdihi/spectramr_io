//! The profile keys a manifest stamps or declares: root-relative exclusions, target reuse, the
//! builder and the generated key set.

use super::super::core::py_json::{Value, parse as json};
use super::model::parse;
use super::profile::from_value;
use super::scan::{build, from_files, from_pairs};
use super::tests::{Tmp, WHEN};
use super::tests_scan_contract::{NONE, profile, rows};
use super::write::manifest_text;

#[test]
fn an_exclude_entry_is_a_legal_root_relative_path() {
    for bad in ["", "/abs", "a/../b", "a//b", "./a", "a\\\\b"] {
        let scan = format!(r#"{{"kind": "files", "subject": "stem", "exclude_dirs": ["{bad}"]}}"#);
        let text = format!(
            r#"{{"key": "x", "path": null, "scan": {scan}, "dataset": {{}}, "layout": {{"files": {{"extension_set": [".dat"]}}}}}}"#
        );
        assert!(from_value(&json(&text).unwrap()).is_err(), "{bad:?}");
    }
}

const REUSE: &str = r#"{"kind": "input_target", "input_contrasts": ["a"], "target_contrasts": ["b"], "status_values": ["p", "u"], "target_reuse": true}"#;
const ONCE: &str = r#"{"kind": "input_target", "input_contrasts": ["a"], "target_contrasts": ["b"], "status_values": ["p", "u"], "target_reuse": false}"#;

fn shared_pairs() -> Vec<Value> {
    let r = |p: &str| {
        format!(
            r#"{{"path": "{p}", "subject_id": "s", "contrast": "a", "target_path": "t/y.dat", "target_contrast": "b", "pairing_status": "p"}}"#
        )
    };
    let Value::Arr(a) = json(&format!("[{},{}]", r("a/x1.dat"), r("a/x2.dat"))).unwrap() else {
        unreachable!()
    };
    a
}

#[test]
fn a_target_is_shared_only_where_the_profile_declares_reuse() {
    let t = Tmp::new();
    for f in ["a/x1.dat", "a/x2.dat", "t/y.dat"] {
        t.touch(f, b"1");
    }
    let files = r#"{"kind": "files", "subject": "stem"}"#;
    for decl in [ONCE, NONE] {
        let p = profile(files, r#"[".dat"]"#, decl);
        let e = from_pairs(&t.0, &p, shared_pairs(), WHEN, true).expect_err(decl);
        assert!(e.to_string().contains("target_reuse"), "{decl}: {e}");
    }
    let p = profile(files, r#"[".dat"]"#, REUSE);
    let m = from_pairs(&t.0, &p, shared_pairs(), WHEN, true).unwrap();
    assert_eq!(m.records.len(), 2);
}

#[test]
fn the_scan_refuses_two_inputs_sharing_a_target_unless_reuse_is_declared() {
    let bids = |decl: &str| profile(r#"{"kind": "bids"}"#, r#"[".dat"]"#, decl);
    let sub = Tmp::new();
    sub.touch("sub-01/sub-01_run-1_a.dat", b"1");
    sub.touch("sub-01/sub-01_run-2_a.dat", b"1");
    sub.touch("sub-01/sub-01_b.dat", b"1");
    let e = build(&sub.0, &bids(ONCE), WHEN, true).expect_err("shared target");
    assert!(e.to_string().contains("target_reuse"), "{e}");
    assert_eq!(
        build(&sub.0, &bids(REUSE), WHEN, true)
            .unwrap()
            .records
            .len(),
        3
    );
    assert!(build(&sub.0, &bids(NONE), WHEN, true).is_ok());
}

#[test]
fn a_reuse_flag_with_no_pairing_declared_is_refused() {
    let t = Tmp::new();
    t.touch("a/x1.dat", b"1");
    let p = profile(
        r#"{"kind": "files", "subject": "stem"}"#,
        r#"[".dat"]"#,
        r#"{"kind": "none", "target_reuse": true}"#,
    );
    let e = build(&t.0, &p, WHEN, true)
        .expect_err("unread knob")
        .to_string();
    assert!(e.contains("target_reuse"), "{e}");
}

#[test]
fn each_builder_stamps_itself_and_the_generated_key_set_is_pinned() {
    let t = Tmp::new();
    t.touch("a/x.dat", b"1");
    let p = profile(
        r#"{"kind": "files", "subject": "stem"}"#,
        r#"[".dat"]"#,
        NONE,
    );
    let scanned = build(&t.0, &p, WHEN, true).unwrap();
    let listed = from_files(&t.0, &p, rows(&["a/x.dat"]), WHEN, true).unwrap();
    let kinds =
        [&scanned, &listed].map(|m| m.generated.str_at("builder").unwrap_or_default().to_owned());
    assert_eq!(kinds, ["scan", "from_files"]);
    let Value::Obj(items) = &scanned.generated else {
        unreachable!()
    };
    let keys: Vec<_> = items.iter().map(|(k, _)| k.as_str()).collect();
    assert_eq!(
        keys,
        [
            "tool",
            "crate_version",
            "created_utc",
            "builder",
            "tree_digest",
            "exclude_dirs",
            "records_digest",
            "digest_algorithm"
        ],
        "a new generated key is a deliberate break: regenerate every manifest"
    );
}

#[test]
fn a_manifest_with_another_key_set_names_its_crate_version_and_the_regeneration() {
    let t = Tmp::new();
    t.touch("a/x.dat", b"1");
    let p = profile(
        r#"{"kind": "files", "subject": "stem"}"#,
        r#"[".dat"]"#,
        NONE,
    );
    let text = manifest_text(&build(&t.0, &p, WHEN, true).unwrap()).unwrap();
    for (from, to) in [
        ("\"builder\"", "\"x_builder\""),
        ("\"target_reuse\"", "\"x_reuse\""),
    ] {
        let e = parse(&text.replacen(from, to, 1), "m.json")
            .expect_err(from)
            .to_string();
        assert!(
            e.contains("crate_version") && e.contains("regenerate it with `manifest_build`"),
            "{e}"
        );
    }
}
