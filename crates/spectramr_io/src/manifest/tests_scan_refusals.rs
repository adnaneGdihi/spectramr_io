//! Refusals of the scanner, the profile table and `load_index`'s source rules, each planted.

use super::super::splits::strategy::Post;
use super::digest::sha256_hex;
use super::load::load_index;
use super::profile::profile;
use super::scan::build;
use super::source;
use super::tests::{Tmp, WHEN, built, m4raw_tree, random};

fn valid() -> super::model::Manifest {
    built(&m4raw_tree(), "m4raw")
}

#[test]
fn the_scanner_refuses_what_it_cannot_parse() {
    let key = |k: &str| profile(k).unwrap();
    let t = Tmp::new();
    t.touch("a.h5", b"x");
    for (k, needle) in [
        ("m4raw", "not an M4Raw release name"),
        ("fastmri_brain", "not a fastMRI brain file name"),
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
    let e = build(&Tmp::new().0, key("m4raw"), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("no records"), "{e}");
    let missing = build(&s.0.join("absent"), key("m4raw"), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(missing.contains("does not exist"), "{missing}");
    let n = Tmp::new();
    n.touch("x.nii.gz", b"x");
    let e = build(&n.0, key("ulf_paired"), WHEN, false)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("sub-<label>"), "{e}");
}

#[test]
fn unknown_profiles_and_misused_sources_raise() {
    let e = profile("fastmri")
        .map(|p| p.key)
        .expect_err("refused")
        .to_string();
    assert!(
        e.contains("no dataset profile \"fastmri\"") && e.contains("m4raw"),
        "{e}"
    );
    let t = m4raw_tree();
    let (s, p) = (random(0.1, 0.1), Post::default());
    let e = load_index(&t.0, None, &s, 1, &p)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("needs a profile"), "{e}");
    let file = t.0.join("m.json");
    source::write(&file, &built(&t, "m4raw")).unwrap();
    let e = load_index(&file, Some("m4raw"), &s, 1, &p)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("applies to a directory"), "{e}");
    let e = load_index(&t.0.join("gone.json"), None, &s, 1, &p)
        .expect_err("refused")
        .to_string();
    assert!(e.contains("gone.json"), "{e}");
}

#[test]
fn sha256_is_over_the_bytes_the_file_holds() {
    let t = Tmp::new();
    let file = t.0.join("m.json");
    let sha = source::write(&file, &valid()).unwrap();
    assert_eq!(sha, sha256_hex(&[&std::fs::read(&file).unwrap()]));
}
