//! Python's `float(str)`, `int(str)` and `str.isspace` over latin-1 text, for the readers that
//! must accept what their Python owner accepts.

/// Python's `str.isspace` over latin-1.
pub fn is_ws(c: char) -> bool {
    matches!(c, '\t'..='\r' | '\x1c'..='\x1f' | ' ' | '\u{85}' | '\u{a0}')
}

pub fn py_float(s: &str) -> Option<f64> {
    let s = s.trim_matches(is_ws);
    if s.contains('_') {
        let b = s.as_bytes();
        let ok = (0..b.len()).all(|i| {
            b[i] != b'_'
                || (i > 0
                    && b[i - 1].is_ascii_digit()
                    && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        });
        return if ok {
            s.replace('_', "").parse().ok()
        } else {
            None
        };
    }
    s.parse().ok()
}

pub fn py_int(s: &str) -> Option<i64> {
    let s = s.trim_matches(is_ws);
    let digits = s.strip_prefix(['+', '-']).unwrap_or(s);
    let b = digits.as_bytes();
    let ok = !b.is_empty()
        && b[0].is_ascii_digit()
        && b.iter().enumerate().all(|(i, c)| {
            c.is_ascii_digit()
                || (*c == b'_'
                    && b[i - 1].is_ascii_digit()
                    && b.get(i + 1).is_some_and(u8::is_ascii_digit))
        });
    if !ok {
        return None;
    }
    s.replace('_', "").parse().ok()
}
