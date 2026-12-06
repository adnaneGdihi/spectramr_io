//! A validator-parser for the one canonical JSON text Python's `json.dumps(sort_keys=True,
//! separators=(",", ":"), ensure_ascii=True, allow_nan=False)` writes. It accepts exactly those
//! bytes and refuses every other encoding of the same value (whitespace, unsorted or duplicate
//! keys, `\/`, uppercase hex, a float that is not Python's `repr`), so a digest over the input is
//! a digest over what Python hashed. Every refusal names its byte offset; nothing here panics on
//! any input. Peak memory: the value tree, O(input) (strings without escapes are borrowed).

use super::canonical_number::number;
pub use super::canonical_number::python_repr;
use std::borrow::Cow;

/// Nesting deeper than this is refused (an array or object opens one level).
pub const MAX_DEPTH: usize = 64;
/// An integer token longer than this is refused; Python ints are unbounded, the plan's are not.
pub const MAX_INT_DIGITS: usize = 64;

#[derive(Clone, Debug, PartialEq)]
pub enum Value<'a> {
    Null,
    Bool(bool),
    /// The canonical decimal token, unconverted.
    Int(&'a str),
    Float(f64),
    Str(Cow<'a, str>),
    Array(Vec<Value<'a>>),
    /// Keys in strictly increasing code-point order.
    Object(Vec<(Cow<'a, str>, Value<'a>)>),
}

impl<'a> Value<'a> {
    pub fn get(&self, key: &str) -> Option<&Value<'a>> {
        match self {
            Value::Object(m) => m
                .binary_search_by(|(k, _)| k.as_ref().cmp(key))
                .ok()
                .map(|i| &m[i].1),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// Why the bytes are not canonical JSON, and where.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NotCanonical {
    pub offset: usize,
    pub what: &'static str,
}

fn at(offset: usize, what: &'static str) -> NotCanonical {
    NotCanonical { offset, what }
}

type Res<T> = std::result::Result<T, NotCanonical>;

/// The value of `bytes`, which must be the canonical text end to end.
pub fn parse(bytes: &[u8]) -> Res<Value<'_>> {
    let mut p = Parser { s: bytes, i: 0 };
    if bytes.is_empty() {
        return p.fail("empty input");
    }
    let v = p.value(0)?;
    if p.i != bytes.len() {
        return p.fail("trailing bytes after the value");
    }
    Ok(v)
}

struct Parser<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> Parser<'a> {
    fn fail<T>(&self, what: &'static str) -> Res<T> {
        Err(at(self.i, what))
    }

    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn eat(&mut self, b: u8, what: &'static str) -> Res<()> {
        if self.peek() == Some(b) {
            self.i += 1;
            Ok(())
        } else {
            self.fail(what)
        }
    }

    fn word(&mut self, w: &[u8], v: Value<'a>) -> Res<Value<'a>> {
        if self.s[self.i..].starts_with(w) {
            self.i += w.len();
            Ok(v)
        } else {
            self.fail("not a JSON value")
        }
    }

    fn value(&mut self, depth: usize) -> Res<Value<'a>> {
        match self.peek() {
            None => self.fail("truncated input"),
            Some(b'n') => self.word(b"null", Value::Null),
            Some(b't') => self.word(b"true", Value::Bool(true)),
            Some(b'f') => self.word(b"false", Value::Bool(false)),
            Some(b'"') => self.string().map(Value::Str),
            Some(b'-' | b'0'..=b'9') => self.number(),
            Some(b'[' | b'{') if depth >= MAX_DEPTH => self.fail("nesting deeper than MAX_DEPTH"),
            Some(b'[') => self.array(depth + 1),
            Some(b'{') => self.object(depth + 1),
            Some(b' ' | b'\n' | b'\r' | b'\t') => self.fail("whitespace is not canonical"),
            Some(_) => self.fail("not a JSON value"),
        }
    }

    fn array(&mut self, depth: usize) -> Res<Value<'a>> {
        self.i += 1;
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.i += 1;
            return Ok(Value::Array(out));
        }
        loop {
            out.push(self.value(depth)?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b']') => {
                    self.i += 1;
                    return Ok(Value::Array(out));
                }
                None => return self.fail("truncated input"),
                Some(_) => return self.fail("expected ',' or ']'"),
            }
        }
    }

    fn object(&mut self, depth: usize) -> Res<Value<'a>> {
        self.i += 1;
        let mut out: Vec<(Cow<'a, str>, Value<'a>)> = Vec::new();
        if self.peek() == Some(b'}') {
            self.i += 1;
            return Ok(Value::Object(out));
        }
        loop {
            let key_at = self.i;
            if self.peek() != Some(b'"') {
                return self.fail("expected a string key");
            }
            let key = self.string()?;
            if let Some((last, _)) = out.last() {
                if key == *last {
                    return Err(at(key_at, "duplicate key"));
                }
                if key < *last {
                    return Err(at(key_at, "keys are not sorted"));
                }
            }
            self.eat(b':', "expected ':' after a key")?;
            out.push((key, self.value(depth)?));
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b'}') => {
                    self.i += 1;
                    return Ok(Value::Object(out));
                }
                None => return self.fail("truncated input"),
                Some(_) => return self.fail("expected ',' or '}'"),
            }
        }
    }

    fn hex4(&mut self) -> Res<u32> {
        let Some(h) = self.s.get(self.i..self.i + 4) else {
            return self.fail("truncated \\u escape");
        };
        let mut v = 0u32;
        for &c in h {
            let d = match c {
                b'0'..=b'9' => c - b'0',
                b'a'..=b'f' => c - b'a' + 10,
                _ => return self.fail("a \\u escape takes four lowercase hex digits"),
            };
            v = v * 16 + u32::from(d);
        }
        self.i += 4;
        Ok(v)
    }

    /// One `\uXXXX` (a surrogate pair counts as one) after the `\u`, as Python escapes it.
    fn unicode(&mut self) -> Res<char> {
        let u = self.hex4()?;
        let short = matches!(u, 0x08 | 0x09 | 0x0a | 0x0c | 0x0d);
        if (0x20..0x7f).contains(&u) || short {
            return self.fail("this character has a shorter canonical form");
        }
        let cp = match u {
            0xd800..=0xdbff => {
                if !self.s[self.i..].starts_with(b"\\u") {
                    return self.fail("lone surrogate");
                }
                self.i += 2;
                let lo = self.hex4()?;
                if !(0xdc00..=0xdfff).contains(&lo) {
                    return self.fail("lone surrogate");
                }
                0x10000 + ((u - 0xd800) << 10) + (lo - 0xdc00)
            }
            0xdc00..=0xdfff => return self.fail("lone surrogate"),
            _ => u,
        };
        char::from_u32(cp).map_or_else(|| self.fail("not a character"), Ok)
    }

    fn string(&mut self) -> Res<Cow<'a, str>> {
        self.i += 1;
        let start = self.i;
        loop {
            let Some(c) = self.peek() else {
                return self.fail("truncated string");
            };
            match c {
                b'"' | b'\\' => {
                    // Checked printable ASCII above, so this cannot fail.
                    let head = std::str::from_utf8(&self.s[start..self.i])
                        .map_err(|_| at(start, "non-ASCII byte"))?;
                    if c == b'\\' {
                        return self.string_rest(head.to_owned());
                    }
                    self.i += 1;
                    return Ok(Cow::Borrowed(head));
                }
                0x20..=0x7e => self.i += 1,
                0x80..=0xff => return self.fail("non-ASCII byte"),
                _ => return self.fail("unescaped control character"),
            }
        }
    }

    /// The rest of a string once one escape has made it owned.
    fn string_rest(&mut self, mut s: String) -> Res<Cow<'a, str>> {
        loop {
            match self.peek() {
                None => return self.fail("truncated string"),
                Some(b'"') => {
                    self.i += 1;
                    return Ok(Cow::Owned(s));
                }
                Some(b'\\') => s.push(self.escape()?),
                Some(c @ 0x20..=0x7e) => {
                    s.push(char::from(c));
                    self.i += 1;
                }
                Some(0x80..=0xff) => return self.fail("non-ASCII byte"),
                Some(_) => return self.fail("unescaped control character"),
            }
        }
    }

    /// The character of the escape at `self.i` (on its backslash).
    fn escape(&mut self) -> Res<char> {
        self.i += 1;
        let Some(c) = self.peek() else {
            return self.fail("truncated escape");
        };
        self.i += 1;
        Ok(match c {
            b'"' => '"',
            b'\\' => '\\',
            b'b' => '\u{8}',
            b'f' => '\u{c}',
            b'n' => '\n',
            b'r' => '\r',
            b't' => '\t',
            b'u' => return self.unicode(),
            _ => {
                self.i -= 1;
                return self.fail("not a canonical escape");
            }
        })
    }

    fn number(&mut self) -> Res<Value<'a>> {
        let start = self.i;
        while let Some(b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') = self.peek() {
            self.i += 1;
        }
        let tok = std::str::from_utf8(&self.s[start..self.i]).unwrap_or_default();
        number(tok).map_err(|what| at(start, what))
    }
}
