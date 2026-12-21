use super::pytext::{json_ascii, path_name};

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
