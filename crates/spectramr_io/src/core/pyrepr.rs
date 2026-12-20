//! Python's `repr` of a `str`, as an owner's message prints it.

/// Double quotes when `s` holds `'` and no `"`, else single quotes; `\`, the quote in use and the
/// ASCII control characters are escaped. Non-ASCII text is kept as is (CPython escapes only the
/// non-printable ones, a table this does not carry).
pub fn py_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if c < ' ' || c == '\u{7f}' => out.push_str(&format!("\\x{:02x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

#[cfg(test)]
mod tests {
    use super::py_str;

    #[test]
    fn quotes_follow_python() {
        assert_eq!(py_str("ab"), "'ab'");
        assert_eq!(py_str("a'b"), "\"a'b\"");
        assert_eq!(py_str("a'b\"c"), "'a\\'b\"c'");
        assert_eq!(py_str("a\\b"), "'a\\\\b'");
        assert_eq!(py_str("a\nb\t\u{1}\u{7f}"), "'a\\nb\\t\\x01\\x7f'");
    }
}
