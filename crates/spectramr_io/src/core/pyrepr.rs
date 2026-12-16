//! Python's `repr` of a `str`, as an owner's message prints it.

/// Double quotes when `s` holds `'` and no `"`, else single quotes with `\` and `'` escaped.
pub fn py_str(s: &str) -> String {
    match (s.contains('\''), s.contains('"')) {
        (true, false) => format!("\"{}\"", s.replace('\\', "\\\\")),
        _ => format!("'{}'", s.replace('\\', "\\\\").replace('\'', "\\'")),
    }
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
    }
}
