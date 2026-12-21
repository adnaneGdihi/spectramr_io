//! CPython's text rules that the published split hashes depend on, where Rust's differ:
//! `str.strip`, `str.casefold`, `PurePosixPath(...).name` and `json.dumps` (`ensure_ascii`).
//!
//! `casefold.txt` is every code point `str.casefold` changes (written by
//! `tests/goldens/gen_casefold_table.py`); the Python test compares it with the interpreter over
//! the whole code space.

use std::sync::OnceLock;

const TABLE: &str = include_str!("casefold.txt");

/// `str.isspace`: Rust's `White_Space` plus the four separators U+001C..U+001F.
fn py_isspace(c: char) -> bool {
    c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)
}

/// `s.strip()`.
pub fn py_strip(s: &str) -> &str {
    s.trim_matches(py_isspace)
}

type Fold = (u32, [u32; 3], u8);

fn table() -> &'static [Fold] {
    static T: OnceLock<Vec<Fold>> = OnceLock::new();
    T.get_or_init(|| {
        let hex = |t: &str| u32::from_str_radix(t, 16).expect("casefold.txt holds hex");
        let mut rows: Vec<Fold> = TABLE
            .lines()
            .filter(|l| !l.starts_with('#') && !l.is_empty())
            .map(|l| {
                let mut it = l.split(' ').map(hex);
                let from = it.next().expect("code point");
                let mut to = [0; 3];
                let n = it.zip(&mut to).map(|(v, slot)| *slot = v).count();
                (from, to, n as u8)
            })
            .collect();
        rows.sort_unstable_by_key(|r| r.0);
        rows
    })
}

/// `s.casefold()`: full Unicode case folding, char by char (no context rules).
pub fn casefold(s: &str) -> String {
    if s.is_ascii() {
        return s.to_ascii_lowercase();
    }
    let t = table();
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match t.binary_search_by_key(&(c as u32), |r| r.0) {
            Ok(i) => out.extend(
                t[i].1[..t[i].2 as usize]
                    .iter()
                    .filter_map(|&u| char::from_u32(u)),
            ),
            Err(_) => out.push(c),
        }
    }
    out
}

/// `str(value).strip().casefold()`: the form every identity key is compared in.
pub fn normalise_identity(s: &str) -> String {
    super::casefold::key(s).into_owned()
}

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
