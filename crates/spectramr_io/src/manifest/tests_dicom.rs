//! The `dicom` scan's rules about folders and profiles; the volumes, the pairing and the identity
//! check need positioned series and are in `tests/test_dicom_manifest.py`.

use super::super::core::dicom::NATIVE_SYNTAXES;
use super::super::core::dicom_plan::tests::write;
use super::super::core::py_json::parse as json;
use super::profile::{from_value, profile_for};
use super::scan::{build, build_without, from_files};
use super::tests::{Tmp, WHEN};
use super::tests_scan_contract::{NONE, profile, rows};

fn refused(t: &Tmp, key: &str) -> String {
    let p = profile_for(key).unwrap();
    build(&t.0, p, WHEN, true).unwrap_err().to_string()
}

fn bad_profile(scan: &str, ext: &str) -> String {
    let text = format!(
        r#"{{"key": "x", "path": null, "scan": {scan}, "dataset": {{"name": "x", "kind": "x", "representation": "image", "pairing": {NONE}}}, "layout": {{"container": "per_volume", "files": {{"extension_set": {ext}}}}}}}"#
    );
    from_value(&json(&text).unwrap()).unwrap_err().to_string()
}

#[test]
fn a_profile_names_its_folder_levels() {
    profile(
        r#"{"kind": "dicom", "folders": ["site", "subject"]}"#,
        "[]",
        NONE,
    );
    for (scan, ext, want) in [
        (r#"{"kind": "dicom"}"#, "[]", "folders"),
        (
            r#"{"kind": "dicom", "folders": ["session"]}"#,
            "[]",
            "no subject level",
        ),
        (
            r#"{"kind": "dicom", "folders": ["subject", "subject"]}"#,
            "[]",
            "twice",
        ),
        (
            r#"{"kind": "dicom", "folders": ["patient"]}"#,
            "[]",
            "unknown folder level",
        ),
        (
            r#"{"kind": "dicom", "folders": ["subject"]}"#,
            r#"[".dcm"]"#,
            "by its content",
        ),
        (
            r#"{"kind": "flat_nifti", "folders": ["subject"]}"#,
            r#"[".nii"]"#,
            "folders",
        ),
    ] {
        let e = bad_profile(scan, ext);
        assert!(e.contains(want), "{scan}: {e}");
    }
}

#[test]
fn a_series_without_a_place_is_refused_and_left_out_only_by_name() {
    let t = Tmp::new();
    std::fs::create_dir_all(t.0.join("sub1/scout")).unwrap();
    write(&t.0.join("sub1/scout"), "IM1", Some(1), NATIVE_SYNTAXES[1]);
    let e = refused(&t, "dicom_folders");
    assert!(
        e.contains("sub1/scout") && e.contains("no place") && e.contains("exclude_dirs"),
        "{e}"
    );
    let p = profile_for("dicom_folders").unwrap();
    let out = |d: &str| {
        build_without(&t.0, p, &[d.to_owned()], (WHEN, true))
            .unwrap_err()
            .to_string()
    };
    assert!(out("sub1/scout").contains("no records"));
    assert!(out("sub1/typo").contains("sub1/scout"));
    assert!(out("../x").contains("escapes"));
}

#[test]
fn folders_the_levels_do_not_fit_raise() {
    let t = Tmp::new();
    write(&t.0, "IM1", Some(1), NATIVE_SYNTAXES[1]);
    assert!(refused(&t, "dicom_folders").contains("above the 1 folder levels"));
    for side in ["train", "val"] {
        let t = Tmp::new();
        std::fs::create_dir_all(t.0.join(side).join("a")).unwrap();
        write(
            &t.0.join(side).join("a"),
            "IM1",
            Some(1),
            NATIVE_SYNTAXES[1],
        );
        assert!(refused(&t, "dicom_folders").contains("a side of a split"));
    }
    let t = Tmp::new();
    std::fs::create_dir_all(t.0.join("cohort1/a")).unwrap();
    write(&t.0.join("cohort1/a"), "IM1", Some(1), NATIVE_SYNTAXES[1]);
    assert!(refused(&t, "dicom_split_folders").contains("unknown side"));
}

#[test]
fn a_listed_volume_belongs_to_a_dicom_profile() {
    let t = Tmp::new();
    t.touch("a.nii", b"1");
    let mut r = rows(&["a.nii"]);
    let super::super::core::py_json::Value::Obj(items) = &mut r[0] else {
        unreachable!()
    };
    let name = super::super::core::py_json::Value::Str("echo1".into());
    items.push(("volume".to_owned(), name));
    let p = profile_for("flat_nifti").unwrap();
    let e = from_files(&t.0, p, r, WHEN, true).unwrap_err().to_string();
    assert!(e.contains("names a volume of a DICOM folder"), "{e}");
}
