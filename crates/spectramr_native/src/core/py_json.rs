//! The bytes Python's `json.dumps` writes with its defaults (`ensure_ascii`, `", "` and `": "`
//! separators, `float.__repr__`) for the values a store holds, and a strict parser for what
//! `json.loads` accepts of them. A store the Python owner wrote and one this crate writes are then
//! the same file, byte for byte.

use super::error::{Error, Result};
use std::fmt::Write;

/// A parsed JSON value. A number keeps its source text, so a message can quote it as written.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Num(f64, String),
    Str(String),
    Arr(Vec<Value>),
    Obj(Vec<(String, Value)>),
}

/// `float.__repr__`: the shortest round-trip digits, positional for `1e-4 <= |x| < 1e16`, else
/// `d.ddde±XX`. Non-finite values are refused here: `json.dumps` would write `NaN`, which no
/// strict reader accepts.
pub fn float_repr(x: f64, out: &mut String) -> Result<()> {
    if !x.is_finite() {
        return Err(Error::Value(format!("{x} is not a finite float")));
    }
    // `{:e}` is Rust's shortest round-trip form, as `repr`'s digits: `-1.25e-5`, `0e0`.
    let sci = format!("{x:e}");
    let (sign, body) = sci
        .strip_prefix('-')
        .map_or(("", sci.as_str()), |b| ("-", b));
    let (mant, exp) = body
        .split_once('e')
        .expect("{:e} always writes an exponent");
    let digits: String = mant.chars().filter(|&c| c != '.').collect();
    let exp = exp.parse::<i32>().expect("{:e} writes an integer exponent");
    let (digits, exp) = half_even(digits, exp, x.abs());
    let decpt = exp + 1;
    out.push_str(sign);
    if decpt <= -4 || decpt > 16 {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let e = decpt - 1;
        let _ = write!(out, "e{}{:02}", if e < 0 { '-' } else { '+' }, e.abs());
    } else if decpt <= 0 {
        out.push_str("0.");
        out.extend(std::iter::repeat_n('0', (-decpt) as usize));
        out.push_str(&digits);
    } else {
        let d = decpt as usize;
        if d >= digits.len() {
            out.push_str(&digits);
            out.extend(std::iter::repeat_n('0', d - digits.len()));
            out.push_str(".0");
        } else {
            out.push_str(&digits[..d]);
            out.push('.');
            out.push_str(&digits[d..]);
        }
    }
    Ok(())
}

/// `(digits, exponent)` of `d.ddd x 10^e` in scientific form.
fn sci_parts(s: &str) -> (String, i32) {
    let (mant, exp) = s.split_once('e').expect("{:e} always writes an exponent");
    let digits = mant.chars().filter(|&c| c != '.').collect();
    (
        digits,
        exp.parse().expect("{:e} writes an integer exponent"),
    )
}

/// Where two shortest digit strings lie equally close to `x` (its exact decimal value is the
/// shortest plus one trailing 5), `repr` keeps the even last digit while `{:e}` rounds up. Only
/// a truncation ending in an even digit differs; that one is taken if it reads back as `x`.
fn half_even(digits: String, exp: i32, x: f64) -> (String, i32) {
    // One digit more, correctly rounded: no tie unless it ends in 5 (cheap, so checked first).
    let (one_more, _) = sci_parts(&format!("{x:.*e}", digits.len()));
    if !one_more.ends_with('5') {
        return (digits, exp);
    }
    // 800 places hold every finite double exactly, so this is the exact value, not a rounding.
    let (exact, e2) = sci_parts(&format!("{x:.800e}"));
    let exact = exact.trim_end_matches('0');
    let n = digits.len();
    if exact.len() != n + 1 || !exact.ends_with('5') || (exact.as_bytes()[n - 1] - b'0') % 2 == 1 {
        return (digits, exp);
    }
    let cand = exact[..n].trim_end_matches('0');
    let cand = if cand.is_empty() { "0" } else { cand };
    let text = format!("{}.{}e{e2}", &cand[..1], &cand[1..]);
    if text.parse::<f64>().ok() == Some(x) {
        return (cand.to_owned(), e2);
    }
    (digits, exp)
}

/// A JSON string as `json.dumps` writes it with `ensure_ascii=True` (lower-case `\uXXXX`, a
/// surrogate pair above the BMP).
pub fn string(s: &str, out: &mut String) {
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

/// `json.loads` of `text`, refusing what it refuses (control characters in strings, extra data).
pub fn parse(text: &str) -> Result<Value> {
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
    };
    let v = p.value()?;
    p.ws();
    if p.i != p.s.len() {
        return Err(p.fail("extra data"));
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl Parser<'_> {
    fn fail(&self, what: &str) -> Error {
        Error::Value(format!("invalid JSON at byte {}: {what}", self.i))
    }

    fn ws(&mut self) {
        while matches!(self.s.get(self.i), Some(b' ' | b'\t' | b'\n' | b'\r')) {
            self.i += 1;
        }
    }

    fn eat(&mut self, lit: &str) -> bool {
        let hit = self.s[self.i..].starts_with(lit.as_bytes());
        if hit {
            self.i += lit.len();
        }
        hit
    }

    fn value(&mut self) -> Result<Value> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'{') => self.object(),
            Some(b'[') => self.array(),
            Some(b'"') => self.string().map(Value::Str),
            Some(b'-' | b'0'..=b'9' | b'N' | b'I') => self.number(),
            _ if self.eat("null") => Ok(Value::Null),
            _ if self.eat("true") => Ok(Value::Bool(true)),
            _ if self.eat("false") => Ok(Value::Bool(false)),
            _ => Err(self.fail("expected a value")),
        }
    }

    fn sequence(&mut self, close: u8, mut item: impl FnMut(&mut Self) -> Result<()>) -> Result<()> {
        self.i += 1;
        self.ws();
        if self.s.get(self.i) == Some(&close) {
            self.i += 1;
            return Ok(());
        }
        loop {
            item(self)?;
            self.ws();
            match self.s.get(self.i) {
                Some(b',') => self.i += 1,
                Some(&c) if c == close => {
                    self.i += 1;
                    return Ok(());
                }
                _ => return Err(self.fail("expected ',' or a closing bracket")),
            }
        }
    }

    fn object(&mut self) -> Result<Value> {
        let mut out = Vec::new();
        self.sequence(b'}', |p| {
            p.ws();
            if p.s.get(p.i) != Some(&b'"') {
                return Err(p.fail("expected a key"));
            }
            let k = p.string()?;
            p.ws();
            if !p.eat(":") {
                return Err(p.fail("expected ':'"));
            }
            out.push((k, p.value()?));
            Ok(())
        })?;
        Ok(Value::Obj(out))
    }

    fn array(&mut self) -> Result<Value> {
        let mut out = Vec::new();
        self.sequence(b']', |p| {
            out.push(p.value()?);
            Ok(())
        })?;
        Ok(Value::Arr(out))
    }

    fn number(&mut self) -> Result<Value> {
        let start = self.i;
        for (lit, v) in [
            ("NaN", f64::NAN),
            ("Infinity", f64::INFINITY),
            ("-Infinity", f64::NEG_INFINITY),
        ] {
            if self.eat(lit) {
                return Ok(Value::Num(v, lit.to_owned()));
            }
        }
        let digits = |p: &mut Self| {
            let d = p.i;
            while matches!(p.s.get(p.i), Some(b'0'..=b'9')) {
                p.i += 1;
            }
            p.i - d
        };
        self.eat("-");
        if !self.eat("0") && digits(self) == 0 {
            return Err(self.fail("expected a digit"));
        }
        let mark = self.i;
        if self.eat(".") && digits(self) == 0 {
            self.i = mark;
        }
        let mark = self.i;
        if matches!(self.s.get(self.i), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.s.get(self.i), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if digits(self) == 0 {
                self.i = mark;
            }
        }
        let text = std::str::from_utf8(&self.s[start..self.i]).expect("ASCII digits");
        // `str::parse::<f64>` rounds correctly, as Python's `float()` does.
        let v = text.parse::<f64>().map_err(|_| self.fail("bad number"))?;
        Ok(Value::Num(v, text.to_owned()))
    }

    fn hex4(&mut self) -> Result<u32> {
        let h = self
            .s
            .get(self.i..self.i + 4)
            .ok_or_else(|| self.fail("short \\u escape"))?;
        let h = std::str::from_utf8(h).map_err(|_| self.fail("bad \\u escape"))?;
        let v = u32::from_str_radix(h, 16).map_err(|_| self.fail("bad \\u escape"))?;
        self.i += 4;
        Ok(v)
    }

    fn string(&mut self) -> Result<String> {
        self.i += 1;
        let mut out = String::new();
        loop {
            let start = self.i;
            while matches!(self.s.get(self.i), Some(&c) if c != b'"' && c != b'\\' && c >= 0x20) {
                self.i += 1;
            }
            out.push_str(std::str::from_utf8(&self.s[start..self.i]).expect("from a &str"));
            match self.s.get(self.i) {
                Some(b'"') => {
                    self.i += 1;
                    return Ok(out);
                }
                Some(b'\\') => self.i += 1,
                _ => return Err(self.fail("unterminated string or control character")),
            }
            let c = *self
                .s
                .get(self.i)
                .ok_or_else(|| self.fail("short escape"))?;
            self.i += 1;
            out.push(match c {
                b'"' => '"',
                b'\\' => '\\',
                b'/' => '/',
                b'b' => '\u{8}',
                b'f' => '\u{c}',
                b'n' => '\n',
                b'r' => '\r',
                b't' => '\t',
                b'u' => self.code_point()?,
                _ => return Err(self.fail("bad escape")),
            });
        }
    }

    fn code_point(&mut self) -> Result<char> {
        let hi = self.hex4()?;
        let cp = if (0xD800..0xDC00).contains(&hi) && self.eat("\\u") {
            let lo = self.hex4()?;
            if !(0xDC00..0xE000).contains(&lo) {
                return Err(self.fail("unpaired surrogate"));
            }
            0x10000 + ((hi - 0xD800) << 10) + (lo - 0xDC00)
        } else {
            hi
        };
        char::from_u32(cp).ok_or_else(|| self.fail("unpaired surrogate"))
    }
}
