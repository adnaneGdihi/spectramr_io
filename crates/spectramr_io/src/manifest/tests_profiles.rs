//! The profile table: the owner rulings pinned, the data validated, `build_all` end to end.

use super::super::core::error::Result;
use super::super::core::py_json::parse;
use super::build_all::build_all;
use super::defaults::merge;
use super::profile::{from_value, keys, profile_for, table};
use super::scan::build;
use super::schema::DATASET;
use super::tests::{Tmp, WHEN, built};

#[test]
fn owner_rulings_are_pinned_in_the_table() {
    let m4: Vec<_> = keys()
        .into_iter()
        .filter(|k| k.starts_with("m4raw"))
        .collect();
    assert_eq!(m4, ["m4raw_data_slicechunked"]);
    let ulf: Vec<_> = keys()
        .into_iter()
        .filter(|k| k.contains("ulf_paired"))
        .collect();
    assert_eq!(ulf, ["ulf_paired_64mt_3t"]);
    for (k, word) in [
        ("mrixfields2026", "refused by name"),
        ("zenodo_15374450_ulf", "duplicate of ulf_paired_64mt_3t"),
        ("ulf_paired_zip_v3", "unextracted zip"),
        ("hand_mrf", "truncated"),
        ("m4raw_registered", "T1_to_T2"),
        ("kirby_kki_multimodal", "not extracted"),
        ("diff5t", "nothing usable"),
    ] {
        let e = profile_for(k)
            .map(|p| p.key.as_str())
            .expect_err("refused")
            .to_string();
        assert!(e.contains(k) && e.contains(word), "{k}: {e}");
    }
}

#[test]
fn every_dataset_of_the_inventory_has_a_profile_or_a_reason() {
    let t = table().unwrap();
    assert!(
        t.profiles.len() + t.refusals.len() >= 60,
        "{}",
        t.profiles.len() + t.refusals.len()
    );
    assert!(t.refusals.iter().all(|r| !r.reason.is_empty()));
}

#[test]
fn a_profile_with_an_unknown_key_or_scan_is_refused() {
    let text = |extra: &str, scan: &str| {
        format!(
            r#"{{"key": "x", "path": null, "scan": {scan}, "dataset": {{"name": "x", "kind": "x", "representation": "image"{extra}}}, "layout": {{"container": "per_file", "files": {{"extension_set": [".h5"]}}}}}}"#
        )
    };
    let go = |t: String| {
        from_value(&parse(&t).unwrap())
            .and_then(|p| p.dataset())
            .map(drop)
    };
    let e = go(text(r#", "bogus": 1"#, r#"{"kind": "cfl"}"#))
        .expect_err("unknown dataset key")
        .to_string();
    assert!(
        e.contains("dataset.bogus") && e.contains("not a schema key"),
        "{e}"
    );
    let e = go(text("", r#"{"kind": "dicomm"}"#))
        .expect_err("unknown scan")
        .to_string();
    assert!(e.contains("unknown scan kind"), "{e}");
    let e = go(text("", r#"{"kind": "files", "subject": "dir"}"#))
        .expect_err("subject")
        .to_string();
    assert!(e.contains("file stem"), "{e}");
    let e = go(text(r#", "standards": ["dicomm"]"#, r#"{"kind": "cfl"}"#))
        .expect_err("vocab")
        .to_string();
    assert!(
        e.contains("unknown standard") && e.contains("profile x"),
        "{e}"
    );
    let mut v = super::defaults::blank(DATASET);
    let e = merge(
        DATASET,
        &mut v,
        &parse(r#"{"source": {"nope": 1}}"#).unwrap(),
        "dataset",
    )
    .expect_err("nested")
    .to_string();
    assert!(e.contains("dataset.source.nope"), "{e}");
}

#[test]
fn the_files_scanner_reads_extension_label_and_contrast() {
    let t = Tmp::new();
    t.touch("a/sub-07_T1.nii.gz", b"x");
    t.touch("a/plain.nii.gz", b"x");
    t.touch("a/notes.txt", b"x");
    t.touch("b.nii.gz", b"x");
    let m = built(&t, "zenodo_8234101_mrf");
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| (r.subject_id.as_str(), r.contrast.as_str()))
        .collect();
    assert_eq!(got, [("plain", "a"), ("sub-07", "a"), ("b", "data")]);
}

#[test]
fn knee_fastmri_holds_only_labelled_volumes() {
    let t = Tmp::new();
    for f in [
        "multicoil_train/multicoil_train/file1.h5",
        "singlecoil_train/singlecoil_train/file2.h5",
        "singlecoil_val/singlecoil_val/file3.h5",
        "multicoil_test/multicoil_test/file4.h5",
        "singlecoil_test/singlecoil_test/file5.h5",
    ] {
        t.touch(f, b"x");
    }
    let m = built(&t, "knee_fastmri");
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| (r.subject_id.as_str(), r.split_hint.as_deref()))
        .collect();
    assert_eq!(
        got,
        [
            ("file1", Some("train")),
            ("file2", Some("train")),
            ("file3", Some("val"))
        ]
    );
}

#[test]
fn brain_fastmri_yields_no_record_from_the_hintless_sim2rank_tree() {
    let t = Tmp::new();
    t.touch("multicoil_train/file_brain_AXT1_100_6000001.h5", b"a");
    t.touch("multicoil_train/file_brain_AXFLAIR_200_6000002.h5", b"b");
    t.touch("sim2rank_data/file_brain_AXT2_100_6000003.h5", b"c");
    t.touch("sim2rank_data/sub/file_brain_AXT1_100_6000004.h5", b"d");
    let m = built(&t, "brain_fastmri");
    assert_eq!(m.records.len(), 2);
    assert!(
        m.records
            .iter()
            .all(|r| r.split_hint.as_deref() == Some("train"))
    );
    assert!(
        m.records
            .iter()
            .all(|r| !r.path.starts_with("sim2rank_data"))
    );
}

#[test]
fn the_ulf_scan_reads_field_strength_from_the_directory() {
    let t = Tmp::new();
    t.touch("Data/3T_data/sub-0011/sub-0011_ses-01_T1w.nii.gz", b"x");
    t.touch("Data/64mT_data/sub-0011/sub-0011_ses-01_T1w.nii.gz", b"x");
    let m = built(&t, "ulf_paired_64mt_3t");
    let fs: Vec<_> = m.records.iter().map(|r| r.field_strength).collect();
    assert_eq!(fs, [Some(3.0), Some(0.064)]);
}

fn ulf(files: &[&str]) -> Result<super::model::Manifest> {
    let t = Tmp::new();
    t.with_excluded("ulf_paired_64mt_3t");
    for f in files {
        t.touch(&format!("Data/{f}"), b"x");
    }
    build(
        &t.0,
        profile_for("ulf_paired_64mt_3t").unwrap(),
        WHEN,
        false,
    )
}

#[test]
fn pairing_stamps_paired_and_unpaired_ulf_and_refuses_two_targets() {
    let lo = |s: &str| format!("64mT_data/sub-{s}/ses-01/sub-{s}_ses-01_T1w.nii.gz");
    let hi = |d: &str, s: &str| format!("3T_data/{d}sub-{s}/sub-{s}_acq-highres_T1w.nii.gz");
    let (a, b, h) = (lo("01"), lo("02"), hi("", "01"));
    let m = ulf(&[&a, &b, &h]).unwrap();
    let got: Vec<_> = m
        .records
        .iter()
        .map(|r| {
            (
                r.subject_id.as_str(),
                r.pairing_status.as_deref(),
                r.target_path.is_some(),
            )
        })
        .collect();
    assert_eq!(
        got,
        [
            ("sub-01", None, false),
            ("sub-01", Some("paired"), true),
            ("sub-02", Some("unpaired_ulf"), false)
        ]
    );
    // A link to the same tree under another name is declared in the profile and not read.
    ulf(&[&a, &h, &hi("3T data/", "01")]).unwrap();
    let e = ulf(&[&a, &h, &hi("copy/", "01")]).unwrap_err().to_string();
    assert!(e.contains("more than one") && e.contains("sub-01"), "{e}");
}

#[test]
fn build_all_writes_refuses_skips_and_reports_a_failing_scan() {
    let db = Tmp::new();
    db.touch(
        "brain/fastmri/multicoil_train/file_brain_AXT2_200_6000001.h5",
        b"x",
    );
    db.touch("knee/fastmri/bad name.h5", b"x");
    db.with_excluded_at("brain/fastmri", "brain_fastmri");
    db.with_excluded_at("knee/fastmri", "knee_fastmri");
    let out = Tmp::new();
    let rows = build_all(&db.0, &out.0.join("m"), WHEN, false).unwrap();
    let by = |k: &str| rows.iter().find(|r| r.key == k).unwrap();
    assert_eq!(
        (by("brain_fastmri").status, by("brain_fastmri").records),
        ("written", 1)
    );
    assert!(out.0.join("m/brain_fastmri.json").is_file());
    let knee = by("knee_fastmri");
    assert_eq!(
        (knee.status, knee.records),
        ("written", 1),
        "{:?}",
        knee.reason
    );
    assert_eq!(by("mrixfields2026").status, "refused");
    assert_eq!(by("hand_mrf").status, "skipped");
    let absent = by("cambridge_mrf");
    assert!(absent.status == "refused" && absent.reason.as_deref().unwrap().contains("absent"));
    db.touch("external/sms_t1_ir_radial/a.cfl", b"x");
    let rows = build_all(&db.0, &out.0.join("m"), WHEN, false).unwrap();
    let cfl = rows.iter().find(|r| r.key == "sms_t1_ir_radial").unwrap();
    assert!(
        cfl.status == "error" && cfl.reason.as_deref().unwrap().contains("a.hdr is missing"),
        "{cfl:?}"
    );
}

#[test]
fn a_knee_scan_in_both_coil_dirs_is_one_subject() {
    let t = Tmp::new();
    for f in [
        "multicoil_train/multicoil_train/file9.h5",
        "singlecoil_train/singlecoil_train/file9.h5",
        "singlecoil_train/singlecoil_train/file8.h5",
    ] {
        t.touch(f, b"x");
    }
    let m = built(&t, "knee_fastmri");
    let ids: Vec<_> = m.records.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids.len(), 3, "the volumes stay distinct records");
    let subjects: std::collections::HashSet<_> =
        m.records.iter().map(|r| r.subject_id.as_str()).collect();
    assert_eq!(
        subjects.len(),
        2,
        "one scan in two coil forms is one subject, so it cannot straddle a split"
    );
}
