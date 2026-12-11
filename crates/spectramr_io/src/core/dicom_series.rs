//! The headers of a DICOM series directory, memoised in the reader cache under the directory and
//! a stamp of its listing, so a read of one slice of a series parses one file, not every header.
//! The stamp hashes each regular file's name and identity (device, inode, size, mtime, ctime) from
//! the stat the listing takes anyway: a file added, removed, replaced or rewritten changes it, and
//! the stale entry is never matched again and ages out of the memo LRU. The memoised headers are
//! the values the uncached pass returns, so reads are bitwise unchanged. Parse errors are not
//! memoised: a broken series raises on every read, as before.
//!
//! Racy-clean rule (git's): timestamps come from a coarse clock, so a same-size rewrite within
//! one tick leaves every stamp field equal. A listing with any file whose mtime or ctime is less
//! than [`RACY_NS`] old is therefore parsed and not memoised.

use super::dicom::{Error, Header, bad, header_from, open_part10};
use super::dicom_tags::err_at;
use super::read_cache::{self, FileId, MemoKey};
use super::scoped_par;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Res<T> = Result<T, Error>;

/// A file changed this recently may change again without moving its stamp.
pub const RACY_NS: i128 = 2_000_000_000;

fn now_ns() -> i128 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos() as i128)
}

/// Regular files of `dir` in name order (symlinks followed, as `Path::is_file`), their stamp, and
/// whether any is racy at `now` (nanoseconds since the epoch).
fn listing(dir: &Path, now: i128) -> Res<(Vec<PathBuf>, u64, bool)> {
    let mut files: Vec<(PathBuf, FileId)> = std::fs::read_dir(dir)
        .map_err(|e| err_at(dir, e))?
        .filter_map(|e| {
            let p = e.ok()?.path();
            let m = std::fs::metadata(&p).ok()?;
            m.is_file().then(|| (p, FileId::of_meta(&m)))
        })
        .collect();
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let racy = files
        .iter()
        .any(|(_, id)| now - id.mtime_ns.max(id.ctime_ns) < RACY_NS);
    let mut h = DefaultHasher::new();
    files.hash(&mut h);
    Ok((
        files.into_iter().map(|(p, _)| p).collect(),
        h.finish(),
        racy,
    ))
}

fn parse_all(dir: &Path, files: &[PathBuf]) -> Res<Vec<Header>> {
    let hs = scoped_par::try_map(files, |f| {
        open_part10(f)?.map(|h| header_from(h, f)).transpose()
    })?;
    let hs: Vec<Header> = hs.into_iter().flatten().collect();
    if hs.is_empty() {
        return bad(format!("{} holds no DICOM file", dir.display()));
    }
    Ok(hs)
}

/// Headers of every DICOM file in `dir`, in file-name order; other files are skipped and each
/// file is opened once. Ordering is geometry's job.
pub fn series_headers(dir: &Path) -> Res<Arc<Vec<Header>>> {
    series_headers_at(dir, now_ns())
}

fn series_headers_at(dir: &Path, now: i128) -> Res<Arc<Vec<Header>>> {
    let (files, stamp, racy) = listing(dir, now)?;
    if racy {
        return Ok(Arc::new(parse_all(dir, &files)?));
    }
    let cost = files
        .iter()
        .map(|f| std::mem::size_of::<Header>() + 2 * f.as_os_str().len() + 512)
        .sum();
    read_cache::memo(MemoKey::DicomSeries(dir.to_path_buf(), stamp), cost, || {
        parse_all(dir, &files)
    })
}

#[cfg(test)]
#[path = "dicom_series_tests.rs"]
mod tests;
