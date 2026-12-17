//! The files under a data root, sorted, and the digest of that listing.

use super::super::super::core::error::{Error, Result};
use super::super::super::splits::side::{self, Side};
use super::super::digest::Stream;
use super::super::record::Record;
use std::collections::HashSet;
use std::path::Path;
use std::time::UNIX_EPOCH;

const MAX_DEPTH: usize = 32;

#[derive(Clone, Debug)]
pub struct Found {
    /// `/`-separated, relative to the root.
    pub rel: String,
    pub size: u64,
    pub mtime_ns: u64,
}

impl Found {
    pub fn name(&self) -> &str {
        self.rel.rsplit_once('/').map_or(&self.rel, |(_, n)| n)
    }

    /// The directory the file is in, `""` at the root.
    pub fn dir(&self) -> &str {
        self.rel.rsplit_once('/').map_or("", |(d, _)| d)
    }
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

fn found(path: &Path, rel: String, meta: &std::fs::Metadata) -> Result<Found> {
    let mtime_ns = meta
        .modified()
        .map_err(|e| io(path, e))?
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as u64);
    Ok(Found {
        rel,
        size: meta.len(),
        mtime_ns,
    })
}

/// The file `rel` under `root`, measured as the walk measures it; a missing file or a
/// directory raises.
pub fn stat(root: &Path, rel: &str) -> Result<Found> {
    let path = root.join(rel);
    match std::fs::metadata(&path) {
        Ok(m) if m.is_file() => found(&path, rel.to_owned(), &m),
        Ok(_) => Err(Error::Value(format!(
            "{}: not a regular file",
            path.display()
        ))),
        Err(e) => Err(Error::Value(format!("{}: {e}", path.display()))),
    }
}

/// Whether the directory `rel_dir` (`/`-separated) is, or lies under, a directory named in `exclude`.
pub fn excluded(rel_dir: &str, exclude: &[String]) -> bool {
    rel_dir.split('/').any(|d| exclude.iter().any(|x| x == d))
}

fn visit(
    dir: &Path,
    rel: &str,
    depth: usize,
    (exclude, hit): (&[String], &mut HashSet<String>),
    out: &mut Vec<Found>,
) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Value(format!(
            "{}: nested deeper than {MAX_DEPTH} (a link loop?)",
            dir.display()
        )));
    }
    for e in std::fs::read_dir(dir).map_err(|e| io(dir, e))? {
        let e = e.map_err(|e| io(dir, e))?;
        let name = e
            .file_name()
            .into_string()
            .map_err(|n| Error::Value(format!("{n:?} in {} is not UTF-8", dir.display())))?;
        if name.starts_with('.') {
            continue;
        }
        let path = e.path();
        let meta = std::fs::metadata(&path).map_err(|e| io(&path, e))?;
        let rel = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        if meta.is_dir() {
            if excluded(&rel, exclude) {
                hit.insert(name_of(&rel).to_owned());
                continue;
            }
            visit(&path, &rel, depth + 1, (exclude, hit), out)?;
        } else if meta.is_file() {
            out.push(found(&path, rel, &meta)?);
        }
    }
    Ok(())
}

fn name_of(rel: &str) -> &str {
    rel.rsplit_once('/').map_or(rel, |(_, n)| n)
}

/// Every regular file under `root` (hidden names skipped), in byte order of the relative path,
/// and the entries of `exclude` that matched no directory. A directory named in `exclude` is not
/// entered.
pub fn list(root: &Path, exclude: &[String]) -> Result<(Vec<Found>, Vec<String>)> {
    let (mut out, mut hit) = (Vec::new(), HashSet::new());
    visit(root, "", 0, (exclude, &mut hit), &mut out)?;
    out.sort_unstable_by(|a, b| a.rel.cmp(&b.rel));
    let unmatched = exclude.iter().filter(|x| !hit.contains(*x)).cloned();
    Ok((out, unmatched.collect()))
}

/// Raises on an `exclude_dirs` entry that names no directory: a stale entry would hide nothing
/// and still be stamped as applied.
pub fn refuse_unmatched(root: &Path, unmatched: &[String]) -> Result<()> {
    match unmatched.first() {
        Some(x) => Err(Error::Value(format!(
            "{}: exclude_dirs names {x:?}, which is no directory under the root",
            root.display()
        ))),
        None => Ok(()),
    }
}

/// The digest of `<rel>\t<size>\n` per file: it changes when a file appears, goes or changes size.
pub fn tree_digest(files: &[Found]) -> String {
    let mut h = Stream::new();
    for f in files {
        h.update(f.rel.as_bytes());
        h.update(b"\t");
        h.update(f.size.to_string().as_bytes());
        h.update(b"\n");
    }
    h.finish()
}

/// `name` without the longest of `ext` it ends with; `fold` ignores ASCII case.
pub fn strip_ext<'a>(name: &'a str, ext: &[String], fold: bool) -> Option<&'a str> {
    let ends = |e: &&String| {
        let (n, e) = (name.as_bytes(), e.as_bytes());
        n.len() >= e.len()
            && if fold {
                n[n.len() - e.len()..].eq_ignore_ascii_case(e)
            } else {
                n.ends_with(e)
            }
    };
    let longest = ext.iter().filter(ends).map(String::len).max()?;
    Some(&name[..name.len() - longest])
}

/// The extensions a scan matches and whether it ignores ASCII case: the one reading of
/// `layout.files.extension_set`, for the scan and for the list builders.
#[derive(Clone, Copy, Debug)]
pub struct Ext<'a> {
    pub set: &'a [String],
    pub fold: bool,
}

impl Ext<'_> {
    pub fn strip<'n>(&self, name: &'n str) -> Option<&'n str> {
        strip_ext(name, self.set, self.fold)
    }
}

/// The side a directory of the path is named after (`multicoil_train`, `val`), as the split
/// reads it.
pub fn split_hint(f: &Found) -> Option<&'static str> {
    f.dir().split('/').find_map(|d| {
        let tail = d.rsplit('_').next().unwrap_or(d);
        side::NAMES.get(tail).map(Side::label)
    })
}

/// A record for `f`: its path is its id.
pub fn base(f: &Found, subject: &str, contrast: &str) -> Record {
    Record {
        id: f.rel.clone(),
        subject_id: subject.to_owned(),
        path: f.rel.clone(),
        contrast: contrast.to_owned(),
        size_bytes: f.size,
        mtime_ns: f.mtime_ns,
        ..Default::default()
    }
}
