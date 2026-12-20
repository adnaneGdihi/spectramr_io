//! The scan and the list builders agree: one extension reading, one pairing declaration, and the
//! directories a walk leaves out are validated, pruned and stamped.

use super::super::core::py_json::{Value, parse as json};
use super::model::parse;
use super::profile::{Profile, from_value};
use super::scan::{build, from_files, from_pairs};
use super::tests::{Tmp, WHEN, try_built};
use super::write::manifest_text;

pub(super) fn profile(scan: &str, ext: &str, pairing: &str) -> Profile {
    let text = format!(
        r#"{{"key": "x", "path": null, "scan": {scan}, "dataset": {{"name": "x", "kind": "x", "representation": "image", "pairing": {pairing}}}, "layout": {{"container": "per_file", "files": {{"extension_set": {ext}}}}}}}"#
    );
    from_value(&json(&text).unwrap()).unwrap()
}

pub(super) fn rows(paths: &[&str]) -> Vec<Value> {
    let r = |p: &&str| format!(r#"{{"path": "{p}", "subject_id": "s", "contrast": "c"}}"#);
    let text = format!("[{}]", paths.iter().map(r).collect::<Vec<_>>().join(","));
    let Value::Arr(a) = json(&text).unwrap() else {
        unreachable!()
    };
    a
}

fn listed(t: &Tmp, p: &Profile, path: &str) -> Result<usize, String> {
    from_files(&t.0, p, rows(&[path]), WHEN, true)
        .map(|m| m.records.len())
        .map_err(|e| e.to_string())
}

pub(super) const NONE: &str = r#"{"kind": "none"}"#;

#[test]
fn from_files_refuses_exactly_what_the_scan_ignores() {
    let t = Tmp::new();
    let (low, up) = (
        "m/file_brain_AXT1_1_6000001.h5",
        "m/file_brain_AXT1_2_6000002.H5",
    );
    t.touch(low, b"1");
    t.touch(up, b"1");
    let h5 = profile(r#"{"kind": "h5_fastmri"}"#, r#"[".h5"]"#, NONE);
    let scanned: Vec<_> = build(&t.0, &h5, WHEN, true)
        .unwrap()
        .records
        .into_iter()
        .map(|r| r.path)
        .collect();
    assert_eq!(scanned, [low]);
    assert_eq!(listed(&t, &h5, low), Ok(1));
    let e = listed(&t, &h5, up).expect_err("the scan ignores it");
    assert!(e.contains(up) && e.contains("no extension"), "{e}");
    // The files scan folds case, so the list builder accepts both spellings it reads.
    let files = profile(
        r#"{"kind": "files", "subject": "stem"}"#,
        r#"[".h5"]"#,
        NONE,
    );
    assert_eq!(build(&t.0, &files, WHEN, true).unwrap().records.len(), 2);
    assert_eq!(
        (listed(&t, &files, low), listed(&t, &files, up)),
        (Ok(1), Ok(1))
    );
}

#[test]
fn a_layout_scan_fixes_its_extension_whatever_the_layout_says() {
    let t = Tmp::new();
    for f in [
        "s/x_0.npy",
        "s/X_1.NPY",
        "a.cfl",
        "a.hdr",
        "A.CFL",
        "notes.txt",
    ] {
        t.touch(f, b"1");
    }
    let (npy, cfl) = (
        profile(r#"{"kind": "npy_slices"}"#, r#"[".dat"]"#, NONE),
        profile(r#"{"kind": "cfl"}"#, "[]", NONE),
    );
    assert_eq!(listed(&t, &npy, "s/x_0.npy"), Ok(1));
    assert_eq!(listed(&t, &cfl, "a.cfl"), Ok(1));
    for (p, path) in [
        (&npy, "s/X_1.NPY"),
        (&npy, "notes.txt"),
        (&cfl, "A.CFL"),
        (&cfl, "a.hdr"),
        (&cfl, "notes.txt"),
    ] {
        let e = listed(&t, p, path).expect_err(path);
        assert!(e.contains(path) && e.contains("no extension"), "{e}");
    }
}

const SKIP: &str = r#"{"kind": "files", "subject": "stem", "exclude_dirs": ["skip"]}"#;

fn skip_tree(size: usize) -> Tmp {
    let t = Tmp::new();
    t.touch("a/x.dat", b"1");
    t.touch("skip/y.dat", &vec![b'y'; size]);
    t.touch("a/skip/z.dat", b"1");
    t
}

#[test]
fn an_excluded_tree_is_pruned_from_the_walk_and_stamped() {
    let p = profile(SKIP, r#"[".dat"]"#, NONE);
    let (a, b) = (skip_tree(1), skip_tree(50));
    let (ma, mb) = (
        build(&a.0, &p, WHEN, true).unwrap(),
        build(&b.0, &p, WHEN, true).unwrap(),
    );
    assert_eq!(
        ma.records.len(),
        2,
        "only the root-relative `skip` is pruned"
    );
    assert!(ma.records.iter().any(|r| r.path == "a/skip/z.dat"));
    assert_eq!(
        ma.tree_digest(),
        mb.tree_digest(),
        "excluded files are not digested"
    );
    let ex = ma.generated.get("exclude_dirs").unwrap();
    assert_eq!(ex, &Value::Arr(vec![Value::Str("skip".into())]));
    let text = manifest_text(&ma).unwrap();
    assert_eq!(parse(&text, "m.json").unwrap(), ma);
    let none = text.replacen("\"exclude_dirs\"", "\"x_dirs\"", 1);
    let e = parse(&none, "m.json")
        .expect_err("a manifest names its exclusions")
        .to_string();
    assert!(e.contains("exclude_dirs") || e.contains("x_dirs"), "{e}");
}

#[test]
fn an_exclude_entry_that_matches_no_directory_is_refused() {
    let t = Tmp::new();
    t.touch("a/x.dat", b"1");
    let p = profile(SKIP, r#"[".dat"]"#, NONE);
    let e = build(&t.0, &p, WHEN, true)
        .expect_err("stale entry")
        .to_string();
    assert!(e.contains("exclude_dirs") && e.contains("\"skip\""), "{e}");
}

#[test]
fn the_scan_pairs_runs_to_one_target_as_from_pairs_does() {
    let t = Tmp::new();
    let lo = |r: u8| format!("Data/64mT_data/sub-01/ses-01/sub-01_ses-01_run-{r}_T1w.nii.gz");
    t.touch(&lo(1), b"a");
    t.touch(&lo(2), b"b");
    t.touch("Data/3T_data/sub-01/sub-01_acq-highres_T1w.nii.gz", b"c");
    let m = try_built(&t, "ulf_paired_64mt_3t", true).unwrap();
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| r.pairing_status.as_deref())
        .collect();
    assert_eq!(
        got.iter().filter(|s| **s == Some("paired")).count(),
        2,
        "{got:?}"
    );
    let targets: Vec<_> = m
        .records
        .iter()
        .filter_map(|r| r.target_path.as_deref())
        .collect();
    assert_eq!(targets.len(), 2);
    assert_eq!(targets[0], targets[1]);
}

const BAD_STATUS: &str = r#"{"kind": "input_target", "input_contrasts": ["a"], "target_contrasts": ["b"], "status_values": ["paired"]}"#;
const BAD_KIND: &str = r#"{"kind": "none", "input_contrasts": ["a"], "target_contrasts": ["b"], "status_values": ["p", "u"]}"#;
const UNEVEN: &str = r#"{"kind": "input_target", "input_contrasts": ["a", "c"], "target_contrasts": ["b"], "status_values": ["p", "u"]}"#;

#[test]
fn both_builders_refuse_a_pairing_declaration_that_cannot_be_applied() {
    let t = Tmp::new();
    t.touch("a/x.dat", b"1");
    t.touch("b/y.dat", b"1");
    let pair = |rows: &str| {
        let Value::Arr(a) = json(rows).unwrap() else {
            unreachable!()
        };
        a
    };
    let row = pair(
        r#"[{"path": "a/x.dat", "subject_id": "s", "contrast": "a", "target_path": "b/y.dat",
             "target_contrast": "b", "pairing_status": "p"}]"#,
    );
    for decl in [BAD_STATUS, BAD_KIND, UNEVEN] {
        let p = profile(
            r#"{"kind": "files", "subject": "stem"}"#,
            r#"[".dat"]"#,
            decl,
        );
        let scan = build(&t.0, &p, WHEN, true).expect_err("scan").to_string();
        let list = from_pairs(&t.0, &p, row.clone(), WHEN, true)
            .expect_err("pairs")
            .to_string();
        assert!(scan.contains("need kind input_target"), "{decl}: {scan}");
        assert_eq!(scan, list, "{decl}");
    }
}
