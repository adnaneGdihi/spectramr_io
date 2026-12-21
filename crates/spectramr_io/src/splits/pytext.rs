//! CPython's text rules that the published split hashes depend on, where Rust's differ:
//! `PurePosixPath(...).name` and `json.dumps` (`ensure_ascii`). Strip and casefold live in
//! `casefold.rs`, the one owner of the identity key.

/// `PurePosixPath(s).name`: the last component, ignoring empty and `.` ones; `""` for none.
pub fn path_name(s: &str) -> &str {
    s.rsplit('/')
        .find(|c| !c.is_empty() && *c != ".")
        .unwrap_or("")
}

/// Appends `s` as `json.dumps(s)` writes it (`ensure_ascii=True`): everything outside
/// space..`~` is escaped, a code point above U+FFFF as a surrogate pair.
pub fn json_ascii(s: &str, out: &mut String) {
    use std::fmt::Write;
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            ' '..='~' => out.push(c),
            _ => {
                let mut units = [0u16; 2];
                for u in c.encode_utf16(&mut units) {
                    let _ = write!(out, "\\u{u:04x}");
                }
            }
        }
    }
    out.push('"');
}
