//! The headers of a DICOM series directory, memoised in the reader cache under the directory and
//! a stamp of its listing, so a read of one slice of a series parses one file, not every header.
//! The stamp hashes each regular file's name and identity (device, inode, size, mtime, ctime) from
//! the stat the listing takes anyway: a file added, removed, replaced or rewritten changes it, and
//! the stale entry is never matched again and ages out of the memo LRU. The memoised headers are
//! the values the uncached pass returns, so reads are bitwise unchanged. Parse errors are not
//! memoised: a broken series raises on every read, as before.
//!
//! Racy-clean rule (`read_cache::is_racy`): the memo checks the directory's own stat, which an
//! in-place rewrite of one file does not move, so a listing with any racy file is parsed and not
//! memoised here.
//!
//! A lost slice raises: an entry that cannot be listed or stat'ed (a dangling link), and a file
//! without `DICM` whose name says it is a slice ([`is_slice_name`]). Any other file without `DICM`
//! beside the slices is skipped, and so is a `DICOMDIR`, which is DICOM but indexes the media.

use super::dicom::{Error, Header, bad, header_in};
use super::dicom_bytes::is_part10;
use super::dicom_source::Source;
use super::dicom_tags::err_at;
use super::read_cache::{self, FileId, MemoKey};
use super::scoped_par;
use std::collections::HashSet;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::sync::Arc;

type Res<T> = Result<T, Error>;

/// Regular files of `dir` in name order (symlinks followed, as `Path::is_file`), their stamp, and
/// whether any is racy.
fn listing(dir: &Path) -> Res<(Vec<PathBuf>, u64, bool)> {
    let mut files: Vec<(PathBuf, FileId)> = Vec::new();
    for e in std::fs::read_dir(dir).map_err(|e| err_at(dir, e))? {
        let p = e.map_err(|e| err_at(dir, e))?.path();
        if p.file_name()
            .is_some_and(|n| n.eq_ignore_ascii_case("DICOMDIR"))
        {
            continue;
        }
        let m = std::fs::metadata(&p).map_err(|e| err_at(&p, e))?;
        if m.is_file() {
            files.push((p, FileId::of_meta(&m)));
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    let racy = files.iter().any(|(_, id)| read_cache::is_racy(id));
    let mut h = DefaultHasher::new();
    files.hash(&mut h);
    Ok((
        files.into_iter().map(|(p, _)| p).collect(),
        h.finish(),
        racy,
    ))
}

/// The files a read of the series folder `dir` opens, in name order: every regular file but a
/// `DICOMDIR`. A node-local copy of the folder needs all of them.
pub fn files(dir: &Path) -> Res<Vec<PathBuf>> {
    Ok(listing(dir)?.0)
}

/// The file name without digits and dots, equal across the slices of one export (`IM0001`, UIDs).
fn name_stem(f: &Path) -> String {
    let name = f.file_name().unwrap_or_default().to_string_lossy();
    name.chars()
        .filter(|c| !c.is_ascii_digit() && *c != '.')
        .collect()
}

/// Whether `f` is named as a slice: a DICOM extension, or the stem of a file that is one.
fn is_slice_name(f: &Path, slices: &HashSet<String>) -> bool {
    let hidden = f
        .file_name()
        .is_some_and(|n| n.as_encoded_bytes().starts_with(b"."));
    let ext = f.extension().unwrap_or_default();
    let dicom = ["dcm", "dicom", "ima"]
        .iter()
        .any(|e| ext.eq_ignore_ascii_case(e));
    !hidden && (dicom || slices.contains(&name_stem(f)))
}

fn parse_all(files: &[PathBuf]) -> Res<Vec<Header>> {
    // Skipping a lost end slice would return a series one slice short with a consistent affine.
    // `Err` holds the length of a file without `DICM`.
    let read = scoped_par::try_map(files, |f| {
        let src = Source::file(f);
        let h = src.open()?;
        let (head, have) = h.head()?;
        if is_part10(&head) {
            header_in(&h, &head, have, false).map(Ok)
        } else {
            Ok(Err(have))
        }
    })?;
    let named = files.iter().zip(&read);
    let slices = named.clone().filter(|(_, r)| r.is_ok());
    let slices = slices.map(|(f, _)| name_stem(f)).collect();
    for (f, r) in named {
        if let Err(have) = r
            && is_slice_name(f, &slices)
        {
            return bad(format!(
                "{}: {have} bytes without the DICM marker are not a DICOM file; the series lost this slice",
                f.display()
            ));
        }
    }
    Ok(read.into_iter().flatten().collect())
}

/// Headers of every DICOM file in `dir`, in file-name order; other files are skipped and each
/// file is opened once. A folder without one raises. Ordering is geometry's job.
pub fn series_headers(dir: &Path) -> Res<Arc<Vec<Header>>> {
    let hs = any_headers(dir)?;
    if hs.is_empty() {
        return bad(format!("{} holds no DICOM file", dir.display()));
    }
    Ok(hs)
}

/// [`series_headers`], empty for a folder that holds no DICOM file.
pub fn any_headers(dir: &Path) -> Res<Arc<Vec<Header>>> {
    let (files, stamp, racy) = listing(dir)?;
    if racy {
        return Ok(Arc::new(parse_all(&files)?));
    }
    let cost = files
        .iter()
        .map(|f| std::mem::size_of::<Header>() + 2 * f.as_os_str().len() + 512)
        .sum();
    read_cache::memo(MemoKey::DicomSeries(dir.to_path_buf(), stamp), cost, || {
        parse_all(&files)
    })
}

#[cfg(test)]
#[path = "dicom_series_tests.rs"]
mod tests;
