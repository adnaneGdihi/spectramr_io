//! Refusals of the scanner, the profile table and `load_index`'s source rules, each planted.

use super::super::splits::naming::Naming;
use super::super::splits::strategy::Post;
use super::digest::hex;
use super::load::load_index;
use super::profile::profile_for;
use super::scan::build;
use super::source;
use super::tests::{Tmp, WHEN, built, m4raw_tree, random};

use super::tests_refusals::{text_of, valid};

#[test]
fn the_scanner_refuses_what_it_cannot_parse() {
    let key = |k: &str| profile_for(k).unwrap();
    let t = Tmp::new();
    t.touch("a.h5", b"x");
    for (k, needle) in [
        ("m4raw_data_slicechunked", "not an M4Raw release name"),
        ("brain_fastmri", "not a fastMRI brain file name"),
    ] {
        let e = build(&t.0, key(k), WHEN, false)
            .expect_err("refused")
            .to_string();
        assert!(e.contains(needle) && e.contains("a.h5"), "{e}");
    }
    let c = Tmp::new();
    c.touch("a.cfl", b"x");
    let e = build(&c.0, key("bart_cfl"), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("a.hdr is missing"), "{e}");
    let s = Tmp::new();
    s.touch("sub/img_x.npy", b"x");
    assert!(build(&s.0, key("npy_slices"), WHEN, false).is_err());
    s.touch("top_1.npy", b"x");
    let e = build(&Tmp::new().0, key("m4raw_data_slicechunked"), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("no records"), "{e}");
    let missing = build(
        &s.0.join("absent"),
        key("m4raw_data_slicechunked"),
        WHEN,
        false,
    )
    .expect_err("refused")
    .to_string();
    assert!(missing.contains("does not exist"), "{missing}");
    let n = Tmp::new();
    n.touch("x.nii.gz", b"x");
    let e = build(&n.0, key("ulf_paired_64mt_3t"), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("sub-<label>"), "{e}");
}

#[test]
fn unknown_profiles_and_misused_sources_raise() {
    let e = profile_for("fastmri")
        .map(|p| p.key.as_str())
        .expect_err("refused")
        .to_string();
    assert!(
        e.contains("no dataset profile \"fastmri\"") && e.contains("m4raw_data_slicechunked"),
        "{e}"
    );
    let t = m4raw_tree();
    let (s, p) = (random(0.1, 0.1), Post::default());
    let e = load_index(&t.0, None, &s, 1, &p, Naming::default())
        .expect_err("refused")
        .to_string();
    assert!(e.contains("needs a profile"), "{e}");
    let file = t.0.join("m.json");
    source::write(&file, &built(&t, "m4raw_data_slicechunked")).unwrap();
    let e = load_index(
        &file,
        Some("m4raw_data_slicechunked"),
        &s,
        1,
        &p,
        Naming::default(),
    )
    .expect_err("refused")
    .to_string();
    assert!(e.contains("applies to a directory"), "{e}");
    let e = load_index(&t.0.join("gone.json"), None, &s, 1, &p, Naming::default())
        .expect_err("refused")
        .to_string();
    assert!(e.contains("gone.json"), "{e}");
}

#[test]
fn sha256_is_over_the_bytes_the_file_holds() {
    let t = Tmp::new();
    let file = t.0.join("m.json");
    let sha = source::write(&file, &valid()).unwrap();
    assert_eq!(sha, hex(&std::fs::read(&file).unwrap()));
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
fn an_excluded_tree_yields_no_record_and_no_hintless_row() {
    let t = m4raw_tree();
    t.touch("gre_data/gre_data/2022061001_GRE01.h5", b"g");
    t.touch("motion/motion/2022061001_T101.h5", b"m");
    let m = super::tests::built(&t, "m4raw_data_slicechunked");
    assert_eq!(m.records.len(), 6);
    assert!(m.records.iter().all(|r| r.split_hint.is_some()));
    assert!(
        m.records
            .iter()
            .all(|r| !r.path.starts_with("gre_data") && !r.path.starts_with("motion"))
    );
}
