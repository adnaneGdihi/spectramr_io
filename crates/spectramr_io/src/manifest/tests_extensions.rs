//! `layout.files.extension_set` is the one list of extensions a scan matches: each scan kind
//! that matches by extension reads it, and a profile without one is refused.

use super::super::core::py_json::parse;
use super::profile::{Profile, from_value};
use super::scan::build;
use super::tests::{Tmp, WHEN};

fn profile(scan: &str, ext: &str) -> Result<Profile, String> {
    let layout = if ext.is_empty() {
        r#"{"container": "per_file"}"#.to_owned()
    } else {
        format!(r#"{{"container": "per_file", "files": {{"extension_set": {ext}}}}}"#)
    };
    let text = format!(
        r#"{{"key": "x", "path": null, "scan": {scan}, "dataset": {{"name": "x", "kind": "x", "representation": "image", "pairing": {{"kind": "none"}}}}, "layout": {layout}}}"#
    );
    from_value(&parse(&text).unwrap()).map_err(|e| e.to_string())
}

fn paths(t: &Tmp, scan: &str, ext: &str) -> Vec<String> {
    let p = profile(scan, ext).unwrap();
    build(&t.0, &p, WHEN, true)
        .map(|m| m.records.into_iter().map(|r| r.path).collect())
        .unwrap_or_else(|e| panic!("{e}"))
}

const FILES: &str = r#"{"kind": "files", "subject": "stem"}"#;
const FASTMRI: &str = r#"{"kind": "h5_fastmri"}"#;
const BIDS: &str = r#"{"kind": "bids"}"#;
const FLAT: &str = r#"{"kind": "flat_nifti"}"#;

#[test]
fn the_files_scan_matches_the_extension_set_and_nothing_else() {
    let t = Tmp::new();
    t.touch("a/x.dat", b"1");
    t.touch("a/y.h5", b"1");
    t.touch("a/Z.DAT", b"1");
    assert_eq!(paths(&t, FILES, r#"[".dat"]"#), ["a/Z.DAT", "a/x.dat"]);
    assert_eq!(paths(&t, FILES, r#"[".h5"]"#), ["a/y.h5"]);
    assert_eq!(paths(&t, FILES, r#"[".h5", ".dat"]"#).len(), 3);
}

#[test]
fn the_h5_scan_matches_the_extension_set() {
    let t = Tmp::new();
    t.touch("multicoil_train/file_brain_AXT1_202_6000001.hdf5", b"1");
    t.touch("multicoil_train/file_brain_AXT1_202_6000002.h5", b"1");
    assert_eq!(
        paths(&t, FASTMRI, r#"[".hdf5"]"#),
        ["multicoil_train/file_brain_AXT1_202_6000001.hdf5"]
    );
    assert_eq!(
        paths(&t, FASTMRI, r#"[".h5"]"#),
        ["multicoil_train/file_brain_AXT1_202_6000002.h5"]
    );
}

#[test]
fn the_bids_and_flat_nifti_scans_match_the_extension_set() {
    let t = Tmp::new();
    t.touch("sub-01/sub-01_T1w.nii", b"1");
    t.touch("sub-02/sub-02_T1w.nii.gz", b"1");
    assert_eq!(paths(&t, BIDS, r#"[".nii"]"#), ["sub-01/sub-01_T1w.nii"]);
    assert_eq!(
        paths(&t, BIDS, r#"[".nii.gz"]"#),
        ["sub-02/sub-02_T1w.nii.gz"]
    );
    assert_eq!(paths(&t, BIDS, r#"[".nii", ".nii.gz"]"#).len(), 2);
    let flat = Tmp::new();
    flat.touch("a.nii", b"1");
    flat.touch("b.mgz", b"1");
    assert_eq!(paths(&flat, FLAT, r#"[".mgz"]"#), ["b.mgz"]);
    assert_eq!(paths(&flat, FLAT, r#"[".nii"]"#), ["a.nii"]);
}

#[test]
fn a_scan_that_matches_by_extension_refuses_a_profile_without_one() {
    for (scan, kind) in [
        (FILES, "files"),
        (FASTMRI, "h5"),
        (r#"{"kind": "h5_m4raw"}"#, "h5"),
        (BIDS, "bids"),
        (FLAT, "flat_nifti"),
    ] {
        for ext in ["", "[]"] {
            let e = profile(scan, ext).expect_err("no extension_set");
            assert!(
                e.contains(&format!("a {kind} scan")) && e.contains("extension_set"),
                "{scan} {ext:?}: {e}"
            );
        }
    }
}

#[test]
fn a_scan_of_one_format_refuses_a_set_that_names_another() {
    const NPY: &str = r#"{"kind": "npy_slices"}"#;
    const CFL: &str = r#"{"kind": "cfl"}"#;
    for (scan, ext) in [
        (NPY, ""),
        (NPY, "[]"),
        (NPY, r#"[".npy"]"#),
        (CFL, r#"[".cfl"]"#),
        (CFL, r#"[".cfl", ".hdr"]"#),
    ] {
        assert!(profile(scan, ext).is_ok(), "{scan} {ext:?}");
    }
    for (scan, ext) in [
        (NPY, r#"[".dat"]"#),
        (NPY, r#"[".npy", ".npz"]"#),
        (CFL, r#"[".hdr"]"#),
        (CFL, r#"[".cfl", ".npy"]"#),
    ] {
        let e = profile(scan, ext).expect_err(ext);
        assert!(e.contains("extension_set") && e.contains("only"), "{e}");
    }
}

#[test]
fn the_retired_scan_extensions_key_is_refused() {
    let e = profile(
        r#"{"kind": "files", "subject": "stem", "extensions": [".h5"]}"#,
        r#"[".h5"]"#,
    )
    .expect_err("a second list of extensions");
    assert!(e.contains("extensions"), "{e}");
}
