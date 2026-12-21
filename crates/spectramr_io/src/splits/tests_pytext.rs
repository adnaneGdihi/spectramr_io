use super::pytext::{casefold, json_ascii, normalise_identity, path_name, py_strip};

#[test]
fn strip_covers_the_separators_rust_trim_keeps() {
    assert_eq!(py_strip("\u{1c}X\u{1d}"), "X");
    assert_eq!(py_strip("\u{a0}\u{2003}z\u{3000}"), "z");
    assert_eq!(py_strip("\u{200b}x"), "\u{200b}x");
    assert_eq!(py_strip("   "), "");
}

#[test]
fn casefold_is_full_folding_without_context() {
    assert_eq!(casefold("Stra\u{df}e"), "strasse");
    assert_eq!(casefold("\u{3a3}\u{391}\u{3a3}"), "\u{3c3}\u{3b1}\u{3c3}");
    assert_eq!(casefold("\u{130}"), "i\u{307}");
    assert_eq!(casefold("\u{fb03}"), "ffi");
    assert_eq!(casefold("\u{1f600}A"), "\u{1f600}a");
    assert_eq!(normalise_identity("  Sub-01 "), "sub-01");
}

#[test]
fn name_follows_purepath() {
    for (p, n) in [
        ("a/b/", "b"),
        ("a/./b", "b"),
        (".", ""),
        ("a/..", ".."),
        ("/", ""),
        ("", ""),
        ("//x//y", "y"),
        ("a\\b", "a\\b"),
        ("./a", "a"),
        ("d/.hidden", ".hidden"),
    ] {
        assert_eq!(path_name(p), n, "{p:?}");
    }
}

#[test]
fn json_escapes_like_ensure_ascii() {
    let mut s = String::new();
    json_ascii("a\"b\\c\n\u{1}\u{7f}\u{e9}\u{1f600}", &mut s);
    assert_eq!(s, "\"a\\\"b\\\\c\\n\\u0001\\u007f\\u00e9\\ud83d\\ude00\"");
}

// #179's table folded a code point newer than Unicode 15.0 to Rust's lowercase; CPython 3.12 knows
// none of the 75 such code points that Rust lowercases, so the identity key leaves them unchanged.
#[test]
fn a_code_point_newer_than_unicode_15_keeps_its_case_in_the_identity_key() {
    for c in ['\u{1c89}', '\u{a7cb}', '\u{a7dc}', '\u{10d50}', '\u{16ea0}'] {
        assert_ne!(c.to_lowercase().collect::<String>(), c.to_string(), "{c:?}");
        let s = format!("a{c}a");
        assert_eq!(super::casefold::key(&s), s.as_str(), "{c:?}");
        assert_eq!(normalise_identity(&s), s, "{c:?}");
    }
}
