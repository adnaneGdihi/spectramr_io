//! `generated.filter`: a manifest without it is byte-identical to before, one with it is
//! strict, and every rule the block carries is planted.

use super::super::core::py_json::{Value, parse as json};
use super::model::{Manifest, parse};
use super::profile::profile_for;
use super::scan::{from_files, from_files_filtered};
use super::tests::{Tmp, WHEN};
use super::write::{manifest_text, render};

const FILTER: &str = r#"{"name": "min_reps", "min_reps": 2, "group_key": ["parent(path)", "subject_id", "contrast"], "scan_tree_digest": "t", "scan_records_digest": "r", "records_scanned": 3, "records_kept": 2, "groups_dropped": ["b/s3/T1w_64mT"]}"#;

const ROWS: &str = r#"[
 {"path": "a/in1.nii.gz", "subject_id": "s1", "contrast": "T1w_64mT"},
 {"path": "a/in2.nii.gz", "subject_id": "s2", "contrast": "T1w_64mT"}]"#;

fn tree() -> Tmp {
    let t = Tmp::new();
    for f in ["a/in1.nii.gz", "a/in2.nii.gz"] {
        t.touch(f, f.as_bytes());
    }
    t
}

fn rows() -> Vec<Value> {
    let Value::Arr(a) = json(ROWS).unwrap() else {
        unreachable!()
    };
    a
}

fn filtered(t: &Tmp, filter: &str) -> super::super::core::error::Result<Manifest> {
    let f = json(filter).unwrap();
    from_files_filtered(
        &t.0,
        profile_for("flat_nifti").unwrap(),
        rows(),
        WHEN,
        false,
        f,
    )
}

fn refused_build(filter: &str, needle: &str) {
    let e = filtered(&tree(), filter).expect_err(needle).to_string();
    assert!(e.contains(needle), "wanted {needle:?} in {e}");
}

#[test]
fn an_unfiltered_manifest_is_byte_identical_to_one_before_the_key_existed() {
    let t = tree();
    let m = from_files(
        &t.0,
        profile_for("flat_nifti").unwrap(),
        rows(),
        WHEN,
        false,
    )
    .unwrap();
    let text = manifest_text(&m).unwrap();
    assert!(!text.contains("\"filter\""), "{text}");
    let tail = text.split("\"generated\": ").nth(1).unwrap();
    let keys = [
        "tool",
        "crate_version",
        "created_utc",
        "builder",
        "tree_digest",
    ];
    let at: Vec<_> = keys
        .iter()
        .chain(&["exclude_dirs", "records_digest", "digest_algorithm"])
        .map(|k| tail.find(&format!("\"{k}\"")).unwrap())
        .collect();
    assert!(
        at.windows(2).all(|w| w[0] < w[1]),
        "generated keys moved: {tail}"
    );
    // Reading and writing the bytes again gives them back, so the manifest digest is unchanged.
    assert_eq!(
        manifest_text(&parse(&text, "plain.json").unwrap()).unwrap(),
        text
    );
}

#[test]
fn a_filter_is_stamped_written_read_back_and_part_of_the_bytes() {
    let t = tree();
    let m = filtered(&t, FILTER).unwrap();
    let text = manifest_text(&m).unwrap();
    let digest_algorithm = text.find("\"digest_algorithm\"").unwrap();
    assert!(text.find("\"filter\": {\"name\": \"min_reps\"").unwrap() > digest_algorithm);
    let back = parse(&text, "filtered.json").unwrap();
    assert_eq!(back, m);
    assert_eq!(
        back.generated.get("filter.min_reps").unwrap(),
        &json("2").unwrap()
    );
    let plain = from_files(
        &t.0,
        profile_for("flat_nifti").unwrap(),
        rows(),
        WHEN,
        false,
    )
    .unwrap();
    assert_ne!(text, manifest_text(&plain).unwrap());
    let other = filtered(&t, &FILTER.replace("\"min_reps\": 2", "\"min_reps\": 3")).unwrap();
    assert_ne!(
        text,
        manifest_text(&other).unwrap(),
        "the filter is in the digested bytes"
    );
}

#[test]
fn a_filter_the_builder_refuses_names_the_key() {
    for (from, to, needle) in [
        (
            "{\"name\"",
            "{\"extra\": 1, \"name\"",
            "unknown key \"extra\"",
        ),
        (
            "\"min_reps\": 2, ",
            "",
            "generated.filter.min_reps: required key is missing",
        ),
        (
            "\"min_reps\": 2",
            "\"min_reps\": \"2\"",
            "min_reps: expected a non-negative integer",
        ),
        ("\"min_reps\": 2", "\"min_reps\": -2", "got -2"),
        ("\"min_reps\": 2", "\"min_reps\": 1", "1 is below 2"),
        ("\"min_reps\": 2", "\"min_reps\": 0", "0 is below 2"),
        (
            "\"name\": \"min_reps\"",
            "\"name\": \"max_reps\"",
            "max_reps",
        ),
        (
            "[\"b/s3/T1w_64mT\"]",
            "\"b/s3\"",
            "groups_dropped: expected an array",
        ),
        ("[\"b/s3/T1w_64mT\"]", "[1]", "expected a string"),
        (
            "[\"b/s3/T1w_64mT\"]",
            "[]",
            "0 dropped groups but 2 of 3 records kept",
        ),
        (
            "\"records_kept\": 2",
            "\"records_kept\": 3",
            "3 but the file has 2 records",
        ),
        (
            "\"records_scanned\": 3",
            "\"records_scanned\": 1",
            "2 of 1 scanned records is not a cut",
        ),
        (
            "[\"parent(path)\", \"subject_id\", \"contrast\"]",
            "[]",
            "must name the columns",
        ),
        (
            "\"scan_tree_digest\": \"t\"",
            "\"scan_tree_digest\": \"\"",
            "must not be empty",
        ),
    ] {
        assert!(FILTER.contains(from), "{from}");
        refused_build(&FILTER.replace(from, to), needle);
    }
    let e = filtered(&tree(), "null")
        .expect_err("not an object")
        .to_string();
    assert!(e.contains("generated.filter: expected an object"), "{e}");
}

#[test]
fn a_filter_the_reader_meets_in_a_file_is_refused_the_same_way() {
    let text = render(&filtered(&tree(), FILTER).unwrap()).unwrap();
    for (from, to, needle) in [
        ("\"min_reps\": 2", "\"min_reps\": 1", "1 is below 2"),
        (
            "\"records_kept\": 2",
            "\"records_kept\": 3",
            "3 but the file has 2 records",
        ),
        ("\"name\": \"min_reps\"", "\"name\": \"other\"", "other"),
        (
            "\"groups_dropped\": [\"b/s3/T1w_64mT\"]",
            "\"groups_dropped\": []",
            "dropped groups",
        ),
        (
            "{\"name\": \"min_reps\"",
            "{\"extra\": 1, \"name\": \"min_reps\"",
            "unknown key \"extra\"",
        ),
        (
            "\"builder\": \"from_files\"",
            "\"builder\": \"scan\"",
            "only a from_files manifest",
        ),
    ] {
        let e = parse(&text.replacen(from, to, 1), "planted.json")
            .expect_err(needle)
            .to_string();
        assert!(
            e.contains(needle) && e.contains("planted.json"),
            "wanted {needle:?} in {e}"
        );
    }
}
