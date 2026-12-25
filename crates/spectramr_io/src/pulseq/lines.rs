//! The file as numbered, non-comment lines grouped by section.

use crate::core::error::{Error, Result};

pub(super) const SECTIONS: [&str; 10] = [
    "VERSION",
    "DEFINITIONS",
    "BLOCKS",
    "RF",
    "GRADIENTS",
    "TRAP",
    "ADC",
    "EXTENSIONS",
    "SHAPES",
    "SIGNATURE",
];

#[derive(Clone, Copy)]
pub(super) struct Line<'a> {
    pub no: usize,
    pub text: &'a str,
}

impl<'a> Line<'a> {
    pub fn err(&self, what: impl std::fmt::Display) -> Error {
        bad(self.no, what)
    }

    pub fn fields(&self) -> Vec<&'a str> {
        self.text.split_whitespace().collect()
    }

    /// The fields, refused unless there are exactly `n` (the format of `item`).
    pub fn exactly(&self, n: usize, item: &str) -> Result<Vec<&'a str>> {
        let f = self.fields();
        if f.len() == n {
            Ok(f)
        } else {
            Err(self.err(format!("{item} takes {n} fields, got {}", f.len())))
        }
    }

    pub fn num(&self, s: &str) -> Result<f64> {
        match s.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            _ => Err(self.err(format!("{s:?} is not a finite number"))),
        }
    }

    pub fn int(&self, s: &str) -> Result<u64> {
        s.parse::<u64>()
            .map_err(|_| self.err(format!("{s:?} is not a non-negative integer")))
    }
}

pub(super) fn bad(line: usize, what: impl std::fmt::Display) -> Error {
    Error::Value(format!("pulseq line {line}: {what}"))
}

/// `(section name, its lines)` in file order; comments and blank lines are dropped.
pub(super) fn sections(text: &str) -> Result<Vec<(&str, Vec<Line<'_>>)>> {
    let mut out: Vec<(&str, Vec<Line<'_>>)> = Vec::new();
    for (i, raw) in text.lines().enumerate() {
        let line = Line {
            no: i + 1,
            text: raw.trim(),
        };
        if line.text.is_empty() || line.text.starts_with('#') {
            continue;
        }
        if let Some(name) = line.text.strip_prefix('[') {
            let name = name
                .strip_suffix(']')
                .ok_or_else(|| line.err(format!("unreadable section header {:?}", line.text)))?;
            if !SECTIONS.contains(&name) {
                return Err(line.err(format!("unknown section [{name}]")));
            }
            if out.iter().any(|(n, _)| *n == name) {
                return Err(line.err(format!("section [{name}] appears twice")));
            }
            out.push((name, Vec::new()));
        } else {
            match out.last_mut() {
                Some((_, l)) => l.push(line),
                None => return Err(line.err("content before the first section")),
            }
        }
    }
    Ok(out)
}
