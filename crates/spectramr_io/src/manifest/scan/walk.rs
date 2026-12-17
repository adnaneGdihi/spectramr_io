//! The files under a data root, sorted, and the digest of that listing.

use super::super::super::core::error::{Error, Result};
use super::super::digest::sha256_hex;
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
        self.rel.rsplit('/').next().unwrap_or(&self.rel)
    }

    pub fn parts(&self) -> Vec<&str> {
        self.rel.split('/').collect()
    }
}

fn io(path: &Path, e: std::io::Error) -> Error {
    Error::Io(format!("{}: {e}", path.display()))
}

fn visit(dir: &Path, rel: &str, depth: usize, out: &mut Vec<Found>) -> Result<()> {
    if depth > MAX_DEPTH {
        return Err(Error::Value(format!(
            "{}: nested deeper than {MAX_DEPTH} (a link loop?)",
            dir.display()
        )));
    }
    let mut names = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| io(dir, e))? {
        let name = e.map_err(|e| io(dir, e))?.file_name();
        let name = name
            .into_string()
            .map_err(|n| Error::Value(format!("{n:?} in {} is not UTF-8", dir.display())))?;
        if !name.starts_with('.') {
            names.push(name);
        }
    }
    names.sort_unstable();
    for name in names {
        let path = dir.join(&name);
        let meta = std::fs::metadata(&path).map_err(|e| io(&path, e))?;
        let rel = if rel.is_empty() {
            name
        } else {
            format!("{rel}/{name}")
        };
        if meta.is_dir() {
            visit(&path, &rel, depth + 1, out)?;
        } else if meta.is_file() {
            let mtime_ns = meta
                .modified()
                .map_err(|e| io(&path, e))?
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos() as u64);
            out.push(Found {
                rel,
                size: meta.len(),
                mtime_ns,
            });
        }
    }
    Ok(())
}

/// Every regular file under `root` (hidden names skipped), in byte order of the relative path.
pub fn list(root: &Path) -> Result<Vec<Found>> {
    let mut out = Vec::new();
    visit(root, "", 0, &mut out)?;
    out.sort_unstable_by(|a, b| a.rel.cmp(&b.rel));
    Ok(out)
}

/// sha256 of `<rel>\t<size>\n` per file: it changes when a file appears, goes or changes size.
pub fn tree_digest(files: &[Found]) -> String {
    let lines: Vec<String> = files
        .iter()
        .map(|f| format!("{}\t{}\n", f.rel, f.size))
        .collect();
    let parts: Vec<&[u8]> = lines.iter().map(String::as_bytes).collect();
    sha256_hex(&parts)
}

/// `train`, `val` or `test` when a directory of the path is named so (`multicoil_train`, `val`).
pub fn split_hint(f: &Found) -> Option<&'static str> {
    let dirs = &f.parts()[..f.parts().len() - 1];
    dirs.iter().find_map(|d| {
        let tail = d.rsplit('_').next().unwrap_or(d);
        ["train", "val", "test"].into_iter().find(|h| *h == tail)
    })
}

pub fn base(f: &Found, id: &str, subject: &str, contrast: &str) -> super::super::record::Record {
    super::super::record::Record {
        id: id.to_owned(),
        subject_id: subject.to_owned(),
        path: f.rel.clone(),
        contrast: contrast.to_owned(),
        size_bytes: f.size,
        mtime_ns: f.mtime_ns,
        ..Default::default()
    }
}
