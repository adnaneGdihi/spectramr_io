//! The number tokens of the canonical text: an integer as Python writes it (kept as its token)
//! or a finite float written as Python's `repr`.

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

/// Python's `repr(v)` of a finite float: shortest round-trip digits, fixed notation for
/// decimal exponents in [-4, 16), else `d.ddde±XX`.
pub fn python_repr(v: f64) -> String {
    let sci = format!("{v:e}");
    let (mant, exp) = sci.split_once('e').unwrap_or((&sci, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let (sign, mant) = match mant.strip_prefix('-') {
        Some(m) => ("-", m),
        None => ("", mant),
    };
    let digits: String = mant.chars().filter(char::is_ascii_digit).collect();
    if !(-4..16).contains(&exp) {
        let (d0, rest) = digits.split_at(1);
        let frac = if rest.is_empty() {
            String::new()
        } else {
            format!(".{rest}")
        };
        let es = if exp < 0 { '-' } else { '+' };
        return format!("{sign}{d0}{frac}e{es}{:02}", exp.unsigned_abs());
    }
    let point = exp + 1;
    let body = if point <= 0 {
        format!("0.{}{digits}", "0".repeat(point.unsigned_abs() as usize))
    } else {
        let p = point as usize;
        if digits.len() <= p {
            format!("{digits}{}.0", "0".repeat(p - digits.len()))
        } else {
            format!("{}.{}", &digits[..p], &digits[p..])
        }
    };
    format!("{sign}{body}")
}
