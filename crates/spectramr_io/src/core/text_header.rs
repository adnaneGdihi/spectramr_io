//! Line reading and data-file names for the text headers of MetaImage and NRRD. Bounded: a line is at most 4 KiB and
//! the header at most 64 KiB, so a header that never ends raises instead of growing a buffer.
//! Peak memory is one line (<= 4 KiB) plus the reader's own buffer.

use super::error::{Error, Result};
use std::io::BufRead;
use std::path::{Component, Path, PathBuf};

pub const LINE_MAX: usize = 4096;
pub const HEADER_MAX: usize = 64 * 1024;

/// The next line without its terminator (`\n` or `\r\n`), or `None` at end of file. `consumed`
/// counts every byte read, terminators included, so it is the header length once parsed.
pub fn read_line<R: BufRead>(r: &mut R, consumed: &mut usize) -> Result<Option<Vec<u8>>> {
    let mut line = Vec::new();
    let mut started = false;
    loop {
        let buf = r.fill_buf()?;
        if buf.is_empty() {
            return Ok(started.then_some(line));
        }
        started = true;
        let (take, end) = match buf.iter().position(|&b| b == b'\n') {
            Some(i) => (i + 1, true),
            None => (buf.len(), false),
        };
        if line.len() + take > LINE_MAX + 2 {
            return Err(Error::Value(format!(
                "header line longer than {LINE_MAX} bytes"
            )));
        }
        line.extend_from_slice(&buf[..take]);
        r.consume(take);
        *consumed += take;
        if *consumed > HEADER_MAX {
            return Err(Error::Value(format!(
                "header longer than {HEADER_MAX} bytes"
            )));
        }
        if end {
            if line.last() == Some(&b'\n') {
                line.pop();
            }
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            return Ok(Some(line));
        }
    }
}

/// `n` whitespace-separated positive integers (MetaImage `DimSize`, NRRD `sizes`); else `bad()`.
pub fn positive_sizes(v: &str, n: usize, bad: impl Fn() -> Error) -> Result<Vec<usize>> {
    let xs = v
        .split_whitespace()
        .map(|t| t.parse::<usize>().ok().filter(|&x| x > 0).ok_or_else(&bad))
        .collect::<Result<Vec<usize>>>()?;
    if xs.len() != n {
        return Err(bad());
    }
    Ok(xs)
}

/// A header line as text; binary bytes in a header raise.
pub fn text(line: &[u8]) -> Result<&str> {
    std::str::from_utf8(line).map_err(|_| Error::Value("header line is not text".into()))
}

/// `name` resolved against the directory of `header`. Absolute paths, `..` and an empty name
/// raise, so a header cannot point a reader outside its own directory.
pub fn sibling_path(header: &Path, name: &str) -> Result<PathBuf> {
    let rel = Path::new(name);
    let normal = rel
        .components()
        .all(|c| matches!(c, Component::Normal(_) | Component::CurDir));
    if !normal || rel.components().next().is_none() {
        return Err(Error::Value(format!(
            "data file {name:?} must be a relative path below the header's directory (no `..`, no absolute path)"
        )));
    }
    Ok(header.parent().unwrap_or(Path::new("")).join(rel))
}
