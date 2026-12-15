//! The number tokens of the canonical text: an integer as Python writes it (kept as its token)
//! or a finite float written as Python's `repr`.

use super::super::core::py_float::float_repr;
use super::canonical_json::{MAX_INT_DIGITS, Value};

/// The value of number token `tok`, or why it is not canonical.
pub fn number(tok: &str) -> Result<Value<'_>, &'static str> {
    if !tok.contains(['.', 'e', 'E']) {
        let digits = tok.strip_prefix('-').unwrap_or(tok);
        let ok = !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && (digits == "0" || !digits.starts_with('0'))
            && tok != "-0";
        if !ok {
            return Err("not a canonical integer");
        }
        if digits.len() > MAX_INT_DIGITS {
            return Err("integer longer than MAX_INT_DIGITS");
        }
        return Ok(Value::Int(tok));
    }
    if tok.len() > 32 {
        return Err("not a canonical float");
    }
    let v: f64 = tok.parse().map_err(|_| "not a canonical float")?;
    if !v.is_finite() {
        return Err("float out of range");
    }
    if python_repr(v) != tok {
        return Err("float is not Python's shortest repr");
    }
    Ok(Value::Float(v))
}

/// Python's `repr(v)` of a finite float; `number` refuses a non-finite one before it gets here.
pub fn python_repr(v: f64) -> String {
    let mut out = String::new();
    // A non-finite `v` is outside the contract: it prints as Rust's `Display` does.
    match float_repr(v, &mut out) {
        Ok(()) => out,
        Err(_) => v.to_string(),
    }
}
