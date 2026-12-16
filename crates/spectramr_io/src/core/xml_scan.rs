//! A forward XML tag scanner that reads attributes: start tags with their attributes, end tags and
//! character data (CDATA included). Comments, processing instructions and a DOCTYPE without an
//! internal subset are skipped. It does not check well-formedness beyond what it needs to read.
//! It is the one XML scanner: the GIFTI, CIFTI and ISMRMRD readers all sit on it.
//!
//! Peak memory: the events borrow the text; only an attribute value or text holding an entity
//! reference is copied. Entities: the five predefined ones and numeric references; any other raises.

use super::error::{Error, Result};
use std::borrow::Cow;

pub struct Attrs<'a>(Vec<(&'a str, Cow<'a, str>)>);

impl Attrs<'_> {
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| v.as_ref())
    }
}

pub enum Event<'a> {
    Start {
        name: &'a str,
        attrs: Attrs<'a>,
        empty: bool,
    },
    End(&'a str),
    Text(Cow<'a, str>),
}

pub struct Scanner<'a> {
    s: &'a str,
    at: usize,
}

fn bad<T>(at: usize, what: &str) -> Result<T> {
    Err(Error::Value(format!("XML: {what} at byte {at}")))
}

fn unescape(raw: &str, at: usize) -> Result<Cow<'_, str>> {
    if !raw.contains('&') {
        return Ok(Cow::Borrowed(raw));
    }
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(i) = rest.find('&') {
        out.push_str(&rest[..i]);
        let tail = &rest[i + 1..];
        let Some(j) = tail.find(';') else {
            return bad(at, "an entity without ';'");
        };
        let name = &tail[..j];
        let ch = match name {
            "amp" => '&',
            "lt" => '<',
            "gt" => '>',
            "quot" => '"',
            "apos" => '\'',
            _ => {
                let num = name.strip_prefix('#');
                let code = match (num.and_then(|n| n.strip_prefix(['x', 'X'])), num) {
                    (Some(h), _) => u32::from_str_radix(h, 16).ok(),
                    (None, Some(d)) => d.parse().ok(),
                    _ => None,
                };
                match code.and_then(char::from_u32) {
                    Some(c) => c,
                    None => return bad(at, &format!("unknown entity &{name};")),
                }
            }
        };
        out.push(ch);
        rest = &tail[j + 1..];
    }
    out.push_str(rest);
    Ok(Cow::Owned(out))
}

impl<'a> Scanner<'a> {
    pub fn new(s: &'a str) -> Self {
        Self { s, at: 0 }
    }

    /// Past `end`, from the current position; `from` is how far into the construct the search starts.
    fn skip_to(&mut self, from: usize, end: &str) -> Result<()> {
        match self.s[self.at + from..].find(end) {
            Some(i) => {
                self.at += from + i + end.len();
                Ok(())
            }
            None => bad(self.at, &format!("no closing {end:?}")),
        }
    }

    fn start_tag(&mut self) -> Result<Event<'a>> {
        let (s, open) = (self.s, self.at);
        let b = s.as_bytes();
        let mut i = open + 1;
        let word = |i: usize, stop: &dyn Fn(u8) -> bool| {
            i + b[i..].iter().position(|&c| stop(c)).unwrap_or(b.len() - i)
        };
        let name_end = word(i, &|c| c.is_ascii_whitespace() || c == b'/' || c == b'>');
        let name = &s[i..name_end];
        i = name_end;
        let mut attrs = Vec::new();
        loop {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            match b.get(i) {
                None => return bad(open, "an unterminated tag"),
                Some(b'>') => {
                    self.at = i + 1;
                    return Ok(Event::Start {
                        name,
                        attrs: Attrs(attrs),
                        empty: false,
                    });
                }
                Some(b'/') if b.get(i + 1) == Some(&b'>') => {
                    self.at = i + 2;
                    return Ok(Event::Start {
                        name,
                        attrs: Attrs(attrs),
                        empty: true,
                    });
                }
                _ => {}
            }
            let key_end = word(i, &|c| c.is_ascii_whitespace() || c == b'=' || c == b'>');
            let key = &s[i..key_end];
            i = key_end;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            if b.get(i) != Some(&b'=') || key.is_empty() {
                return bad(i, &format!("attribute {key:?} has no '='"));
            }
            i += 1;
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            let quote = match b.get(i) {
                Some(&q @ (b'"' | b'\'')) => q,
                _ => return bad(i, &format!("attribute {key:?} is not quoted")),
            };
            let Some(len) = b[i + 1..].iter().position(|&c| c == quote) else {
                return bad(i, "an unterminated attribute value");
            };
            attrs.push((key, unescape(&s[i + 1..i + 1 + len], i)?));
            i += len + 2;
        }
    }
}

impl<'a> Iterator for Scanner<'a> {
    type Item = Result<Event<'a>>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let rest = &self.s[self.at..];
            if rest.is_empty() {
                return None;
            }
            if !rest.starts_with('<') {
                let end = rest.find('<').unwrap_or(rest.len());
                let at = self.at;
                self.at += end;
                return Some(unescape(&rest[..end], at).map(Event::Text));
            }
            let step = if rest.starts_with("<!--") {
                self.skip_to(4, "-->")
            } else if let Some(body) = rest.strip_prefix("<![CDATA[") {
                let Some(n) = body.find("]]>") else {
                    return Some(bad(self.at, "an unterminated CDATA section"));
                };
                self.at += 9 + n + 3;
                return Some(Ok(Event::Text(Cow::Borrowed(&body[..n]))));
            } else if rest.starts_with("<?") {
                self.skip_to(2, "?>")
            } else if rest.starts_with("<!") {
                let head = rest.find('>').map_or(rest, |i| &rest[..i]);
                if head.contains('[') {
                    return Some(bad(self.at, "a DOCTYPE internal subset is not supported"));
                }
                self.skip_to(2, ">")
            } else if let Some(body) = rest.strip_prefix("</") {
                let Some(n) = body.find('>') else {
                    return Some(bad(self.at, "an unterminated end tag"));
                };
                self.at += 2 + n + 1;
                return Some(Ok(Event::End(body[..n].trim())));
            } else {
                return Some(self.start_tag());
            };
            if let Err(e) = step {
                return Some(Err(e));
            }
        }
    }
}

#[cfg(test)]
#[path = "xml_scan_tests.rs"]
mod tests;
