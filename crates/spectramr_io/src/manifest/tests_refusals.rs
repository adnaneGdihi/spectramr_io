//! Every refusal of manifest v1, each planted: the violating file is built from a valid one with
//! one change, so the message asserted is the only thing wrong with it.

use super::super::core::py_json::Value;
use super::defaults::{V, set};
use super::model::{Manifest, parse, records_digest};
use super::profile::profile;
use super::record::Record;
use super::scan::build;
use super::source;
use super::tests::{Tmp, WHEN, built, m4raw_tree};
use super::write::{manifest_text, render};

fn valid() -> Manifest {
    built(&m4raw_tree(), "m4raw")
}

fn text_of(mut m: Manifest) -> String {
    m.generated.records_sha256 = records_digest(&m.records).unwrap();
    render(&m).unwrap()
}

fn refused(text: &str, needle: &str) {
    let e = parse(text, "planted.json")
        .expect_err("must refuse")
        .to_string();
    assert!(
        e.contains(needle) && e.contains("planted.json"),
        "wanted {needle:?} in {e}"
    );
}

fn with_record(f: impl Fn(&mut Record)) -> String {
    let mut m = valid();
    f(&mut m.records[0]);
    text_of(m)
}

fn push_key(v: &mut Value, under: &str, key: &str) {
    let Value::Obj(items) = v else { panic!() };
    let Some((_, Value::Obj(inner))) = items.iter_mut().find(|(k, _)| k == under) else {
        panic!()
    };
    inner.push((key.to_owned(), Value::Null));
}

#[test]
fn the_unmodified_manifest_is_accepted() {
    assert!(parse(&text_of(valid()), "ok.json").is_ok());
}

#[test]
fn unknown_keys_raise_at_every_level() {
    refused(
        &text_of(valid()).replacen("\"data_root\"", "\"data_root\": \"\", \"data_root\"", 1),
        "duplicate key \"data_root\"",
    );
    let t = text_of(valid());
    refused(
        &t.replacen("\"data_root\"", "\"surprise\": 1, \"data_root\"", 1),
        "unknown key \"surprise\"",
    );
    refused(
        &t.replacen("\"access_tier\"", "\"bogus\": null, \"access_tier\"", 1),
        "dataset.source: unknown key \"bogus\"",
    );
    let mut m = valid();
    push_key(&mut m.dataset, "source", "bogus");
    let e = manifest_text(&m)
        .expect_err("the writer refuses")
        .to_string();
    assert!(e.contains("unknown key \"bogus\""), "{e}");
    refused(
        &t.replacen("{\"id\"", "{\"idx\": 1, \"id\"", 1),
        "records[0]: unknown key \"idx\"",
    );
    refused(
        &t.replacen("\"tool\"", "\"tool2\": 1, \"tool\"", 1),
        "generated: unknown key",
    );
}

#[test]
fn a_missing_key_raises() {
    let t = text_of(valid());
    refused(
        &t.replacen("\"domain\": \"brain\", ", "", 1),
        "dataset.domain: required key is missing",
    );
    refused(
        &t.replacen(", \"mtime_ns\"", ", \"mtime\"", 1),
        "mtime_ns: required key is missing",
    );
}

#[test]
fn every_other_version_is_refused_by_name() {
    let t = text_of(valid());
    for v in ["\"2\"", "\"1.0\"", "1", "\"v1\"", "null"] {
        refused(
            &t.replacen(
                "\"manifest_version\": \"1\"",
                &format!("\"manifest_version\": {v}"),
                1,
            ),
            "unsupported manifest_version",
        );
    }
    refused(
        &t.replacen("{\"manifest_version\": \"1\",\n", "{", 1),
        "unsupported manifest_version absent",
    );
    refused(
        &t.replacen(
            "\"manifest_version\": \"1\"",
            "\"manifest_version\": \"3.0\"",
            1,
        ),
        "\"3.0\"",
    );
}

#[test]
fn pickles_and_archives_are_refused_by_name() {
    for name in ["m.pkl", "m.pickle", "m.zip"] {
        let e = source::read(std::path::Path::new(name))
            .expect_err("refused")
            .to_string();
        assert!(
            e.contains(name) && (e.contains("pickle") || e.contains("zip")),
            "{e}"
        );
    }
    refused(
        &with_record(|r| r.path = "x/a.pkl".into()),
        "a pickle is refused",
    );
    refused(
        &with_record(|r| r.target_path = Some("x/a.zip".into())),
        "unextracted zip",
    );
    let t = Tmp::new();
    t.touch("data.zip", b"PK");
    let e = build(&t.0, profile("m4raw").unwrap(), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(
        e.contains("unextracted zip") && e.contains("data.zip"),
        "{e}"
    );
    let e = build(
        &t.0.join("data.zip"),
        profile("m4raw").unwrap(),
        WHEN,
        false,
    )
    .expect_err("refused")
    .to_string();
    assert!(e.contains("unextracted zip"), "{e}");
}

#[test]
fn paths_cannot_leave_the_data_root() {
    for p in [
        "../x.h5",
        "a/../../x.h5",
        "/abs/x.h5",
        "a//b.h5",
        "./a.h5",
        "a\\b.h5",
        "",
    ] {
        let t = with_record(|r| r.path = p.to_owned());
        let e = parse(&t, "planted.json")
            .expect_err("must refuse")
            .to_string();
        assert!(e.contains("records[0]") && !e.is_empty(), "{p:?}: {e}");
    }
    refused(
        &with_record(|r| r.coil_map_path = Some("../maps.h5".into())),
        "escapes data_root",
    );
    refused(
        &with_record(|r| r.target_path = Some("/etc/passwd".into())),
        "relative path",
    );
}

#[test]
fn duplicate_record_ids_raise() {
    let mut m = valid();
    m.records[1].id = m.records[0].id.clone();
    refused(&text_of(m), "duplicate record id");
}

#[test]
fn closed_vocabularies_raise() {
    for (key, v, needle) in [
        (
            "standards",
            V::L(&["h5", "dicomm"]),
            "unknown standard \"dicomm\"",
        ),
        (
            "data_kinds",
            V::L(&["kspace", "k-space"]),
            "unknown data_kind \"k-space\"",
        ),
        ("representation", V::S("spectrum"), "unknown representation"),
        (
            "acquisition.trajectory",
            V::S("rosette"),
            "unknown trajectory",
        ),
        (
            "contrasts.roles",
            V::R(&[("T1", "label")]),
            "unknown contrast role",
        ),
    ] {
        let mut m = valid();
        set(&mut m.dataset, key, &v).unwrap();
        refused(&text_of(m), needle);
    }
    let mut m = valid();
    set(&mut m.layout, "container", &V::S("per_study")).unwrap();
    refused(&text_of(m), "unknown container");
    let mut m = valid();
    set(&mut m.layout, "identity", &V::L(&["patient"])).unwrap();
    refused(&text_of(m), "unknown identity column");
}

#[test]
fn a_wrong_type_raises() {
    let mut m = valid();
    set(&mut m.dataset, "acquisition.n_coils", &V::S("four")).unwrap();
    refused(&text_of(m), "n_coils: expected a non-negative integer");
    let mut m = valid();
    set(
        &mut m.dataset,
        "requirements.needs_extraction",
        &V::S("yes"),
    )
    .unwrap();
    refused(&text_of(m), "expected true or false");
    refused(
        &text_of(valid()).replacen("\"size_bytes\": 15", "\"size_bytes\": -1", 1),
        "size_bytes",
    );
}

#[test]
fn an_edited_file_fails_its_digest_and_counts() {
    let t = text_of(valid());
    refused(
        &t.replacen(
            "\"subject_id\": \"2022061005\"",
            "\"subject_id\": \"2022061099\"",
            1,
        ),
        "records_sha256",
    );
    let mut m = valid();
    set(&mut m.dataset, "counts.records", &V::U(99)).unwrap();
    refused(&text_of(m), "counts.records");
    let mut m = valid();
    set(&mut m.dataset, "counts.subjects", &V::U(1)).unwrap();
    refused(&text_of(m), "counts.subjects");
    let mut m = valid();
    m.data_root = "relative/dir".into();
    refused(&text_of(m), "neither absolute nor ''");
}

#[test]
fn a_missing_data_root_is_refused_by_name() {
    let t = Tmp::new();
    let mut m = valid();
    m.data_root = "/nonexistent/spectramr_manifest_root".into();
    let file = t.0.join("m.json");
    std::fs::write(&file, text_of(m)).unwrap();
    let e = source::read(&file).expect_err("refused").to_string();
    assert!(
        e.contains("data_root") && e.contains("does not exist") && e.contains("m.json"),
        "{e}"
    );
}

#[test]
fn the_tool_and_json_syntax_are_checked() {
    refused(
        &text_of(valid()).replace("spectramr_io.manifest", "other"),
        "tool",
    );
    refused("{\"manifest_version\": \"1\"", "invalid JSON");
    refused("[1]", "a manifest is a JSON object");
}
