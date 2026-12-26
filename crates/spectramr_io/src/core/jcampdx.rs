//! ParaVision parameter files (`acqp`, `method`, `visu_pars`, `reco`): JCAMP-DX records
//! `##$NAME=value` as text, and their values as numbers, words, strings or structs on request.
//!
//! An array declares its size on the assignment line (`##$X=( 2, 3 )`) and its values follow on
//! the next lines, wrapped near column 80. Between values a line break is a blank; inside a
//! `<...>` string it was inserted by the writer and is dropped. `$$` starts a comment line. ParaVision 360 also
//! writes runs as `@N*(value)`. A record starts at every line that begins with `##`.
//!
//! Peak memory: the file (at most [`MAX_FILE`]) twice while it is parsed, once after, plus 16 bytes per value of the
//! parameter being read; one parameter expands to at most `MAX_VALUES` values, so a run count a
//! file merely declares cannot allocate more than 64 MiB.

use super::error::{Error, Result};
use super::jcampdx_values::{clip, fields, push_values, unquote};
use super::staged;
use std::collections::HashMap;
use std::io::Read;
use std::ops::Range;
use std::path::Path;

/// Largest parameter file accepted; a real one is at most a few megabytes.
pub const MAX_FILE: u64 = 64 << 20;

/// One parameter file.
#[derive(Debug, Default)]
pub struct Params {
    name: String,
    text: String,
    at: HashMap<String, Range<usize>>,
}

impl Params {
    /// The parameters of `path`, or `None` when there is no such file.
    pub fn read(path: &Path) -> Result<Option<Self>> {
        let name = path
            .file_name()
            .map_or_else(String::new, |n| n.to_string_lossy().into_owned());
        let file = match staged::open(path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::Io(format!("{}: {e}", path.display()))),
        };
        let mut bytes = Vec::new();
        file.take(MAX_FILE + 1).read_to_end(&mut bytes)?;
        if bytes.len() as u64 > MAX_FILE {
            return Err(Error::Value(format!(
                "parameter file {name} is larger than {MAX_FILE} bytes"
            )));
        }
        Self::parse(&name, &String::from_utf8_lossy(&bytes)).map(Some)
    }

    /// The records of `text`; `name` is the file's, for error messages.
    pub fn parse(name: &str, text: &str) -> Result<Self> {
        let mut kept = String::with_capacity(text.len());
        let mut at = HashMap::new();
        let mut open: Option<(String, usize)> = None;
        for line in text.lines().filter(|l| !l.starts_with("$$")) {
            kept.push_str(line);
            if let Some(rest) = line.strip_prefix("##") {
                if let Some((key, from)) = open.take() {
                    at.insert(key, from..kept.len() - line.len());
                }
                if let Some((key, value)) = rest.split_once('=') {
                    let key = key.strip_prefix('$').unwrap_or(key).trim();
                    open = Some((key.to_owned(), kept.len() - value.len()));
                }
            }
            kept.push('\n');
        }
        if let Some((key, from)) = open {
            at.insert(key, from..kept.len());
        }
        if at.is_empty() {
            return Err(Error::Value(format!(
                "{name} holds no JCAMP-DX record (##NAME=value)"
            )));
        }
        Ok(Params {
            name: name.to_owned(),
            text: kept,
            at,
        })
    }

    /// The file's text without its comment lines.
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn has(&self, key: &str) -> bool {
        self.at.contains_key(key)
    }

    /// The value text of `key` with its declared array size split off.
    fn value(&self, key: &str) -> Option<(Vec<usize>, &str)> {
        let v = self.text.get(self.at.get(key)?.clone())?;
        let Some((head, body)) = v.split_once('\n') else {
            return Some((Vec::new(), v));
        };
        let dims = head
            .trim()
            .strip_prefix("( ")
            .and_then(|h| h.strip_suffix(')'))
            .and_then(|h| {
                h.split(',')
                    .map(|n| n.trim().parse().ok())
                    .collect::<Option<Vec<usize>>>()
            });
        Some(match dims {
            Some(d) => (d, body),
            None => (Vec::new(), v),
        })
    }

    fn bad(&self, key: &str, why: &str) -> Error {
        Error::Value(format!("{}: ##${key} {why}", self.name))
    }

    /// The declared array size, empty for a scalar.
    pub fn dims(&self, key: &str) -> Vec<usize> {
        self.value(key).map_or_else(Vec::new, |v| v.0)
    }

    /// The values: words, whole `<...>` strings and whole `(...)` structs, runs expanded.
    pub fn values(&self, key: &str) -> Result<Option<Vec<&str>>> {
        let Some((_, body)) = self.value(key) else {
            return Ok(None);
        };
        let mut out = Vec::new();
        push_values(body, &mut out, 0).map_err(|why| self.bad(key, why))?;
        Ok(Some(out))
    }

    pub fn floats(&self, key: &str) -> Result<Option<Vec<f64>>> {
        let Some(v) = self.values(key)? else {
            return Ok(None);
        };
        v.into_iter()
            .map(|t| {
                t.parse::<f64>()
                    .map_err(|_| self.bad(key, &format!("holds {:?}, not a number", clip(t))))
            })
            .collect::<Result<_>>()
            .map(Some)
    }

    pub fn ints(&self, key: &str) -> Result<Option<Vec<i64>>> {
        let Some(v) = self.values(key)? else {
            return Ok(None);
        };
        v.into_iter()
            .map(|t| {
                t.parse::<i64>()
                    .map_err(|_| self.bad(key, &format!("holds {:?}, not an integer", clip(t))))
            })
            .collect::<Result<_>>()
            .map(Some)
    }

    /// The first value as an integer.
    pub fn int(&self, key: &str) -> Result<Option<i64>> {
        Ok(self.ints(key)?.and_then(|v| v.first().copied()))
    }

    pub fn float(&self, key: &str) -> Result<Option<f64>> {
        Ok(self.floats(key)?.and_then(|v| v.first().copied()))
    }

    /// The first value as text: an enumeration word, or a string without its `<>`.
    pub fn string(&self, key: &str) -> Result<Option<String>> {
        Ok(self
            .values(key)?
            .and_then(|v| v.first().map(|t| unquote(t))))
    }

    /// The fields of every struct of `key`.
    pub fn structs(&self, key: &str) -> Result<Option<Vec<Vec<String>>>> {
        let Some(v) = self.values(key)? else {
            return Ok(None);
        };
        v.into_iter()
            .map(|t| fields(t).ok_or_else(|| self.bad(key, "holds a value that is no struct")))
            .collect::<Result<_>>()
            .map(Some)
    }
}

#[cfg(test)]
#[path = "jcampdx_tests.rs"]
mod tests;
