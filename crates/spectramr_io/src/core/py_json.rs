//! The bytes Python's `json.dumps` writes with its defaults (`ensure_ascii`, `", "` and `": "`
//! separators, `float.__repr__`) for the values a store holds, and a strict parser for what
//! `json.loads` accepts of them. A store the Python owner wrote and one this crate writes are then
//! the same file, byte for byte.

use super::error::{Error, Result};
use std::fmt::Write;

pub use super::py_float::float_repr;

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

impl Value {
    /// The value at a dotted path of object keys (`"counts.records"`).
    pub fn get(&self, path: &str) -> Option<&Value> {
        path.split('.').try_fold(self, |v, k| match v {
            Value::Obj(items) => items.iter().find(|(n, _)| n == k).map(|(_, x)| x),
            _ => None,
        })
    }

    /// `get` as a string; `None` when absent or not a string.
    pub fn str_at(&self, path: &str) -> Option<&str> {
        match self.get(path) {
            Some(Value::Str(s)) => Some(s),
            _ => None,
        }
    }
}

/// `v` as `json.dumps` writes it with its defaults; an integer keeps its digits (a nanosecond
/// stamp is past 2**53) and any other number is its `float.__repr__`.
pub fn dump(v: &Value, out: &mut String) -> Result<()> {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Num(_, t) if !t.is_empty() && t.bytes().all(|b| b.is_ascii_digit()) => {
            out.push_str(t)
        }
        Value::Num(x, _) => float_repr(*x, out)?,
        Value::Str(s) => string(s, out),
        Value::Arr(a) => {
            out.push('[');
            for (i, x) in a.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                dump(x, out)?;
            }
            out.push(']');
        }
        Value::Obj(o) => {
            out.push('{');
            for (i, (k, x)) in o.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                string(k, out);
                out.push_str(": ");
                dump(x, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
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

/// Nesting limit. The stores nest at most five deep; `json.loads` itself gives out near 1000.
const MAX_DEPTH: usize = 64;

/// `json.loads` of `text`, refusing what it refuses (control characters in strings, extra data).
pub fn parse(text: &str) -> Result<Value> {
    let mut p = Parser {
        s: text.as_bytes(),
        i: 0,
        depth: 0,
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
    depth: usize,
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
            Some(b'{') => self.nested(Self::object),
            Some(b'[') => self.nested(Self::array),
            Some(b'"') => self.string().map(Value::Str),
            Some(b'-' | b'0'..=b'9' | b'N' | b'I') => self.number(),
            _ if self.eat("null") => Ok(Value::Null),
            _ if self.eat("true") => Ok(Value::Bool(true)),
            _ if self.eat("false") => Ok(Value::Bool(false)),
            _ => Err(self.fail("expected a value")),
        }
    }

    fn nested(&mut self, open: fn(&mut Self) -> Result<Value>) -> Result<Value> {
        if self.depth == MAX_DEPTH {
            return Err(self.fail(&format!("nesting deeper than {MAX_DEPTH}")));
        }
        self.depth += 1;
        let v = open(self);
        self.depth -= 1;
        v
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
        let v = h
            .iter()
            .try_fold(0u32, |acc, &b| Some((acc << 4) | (b as char).to_digit(16)?))
            .ok_or_else(|| self.fail("bad \\u escape"))?;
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

#[cfg(test)]
#[path = "py_json_tests.rs"]
mod tests;
