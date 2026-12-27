//! The read of one volume for a dataset, whole or one slice of it. The first read of a volume parses
//! the headers of its folder; the ordered headers are kept in the reader cache
//! (`MemoKey::DicomVolume`), so the next read costs a `stat` of the folder, a `stat` of each file it
//! picks and one read of their pixels, however many other files the folder holds.
//!
//! A kept volume is used only while the identity of the folder and of every picked file are the ones
//! its headers were read under; otherwise the folder is read again. A file of the folder that is
//! rewritten in place and not picked goes unseen, as no byte of it is served. Nothing is written to
//! disk, so any number of processes may read one folder.

use super::dicom_plan::Plan;
use super::dicom_source::Source;
use super::dicom_volumes::{Volume, one};
use super::error::Result;
use super::read_cache::{self, FileId, MemoKey, is_racy};
use super::select::Ax;
use std::path::Path;

/// Whether every file `p` will read is still the one its header describes.
fn current(p: &Plan) -> bool {
    p.picked.iter().all(|s| {
        let h = &p.files[s.file];
        h.id.is_some() && FileId::stat(h.path()).ok() == h.id
    })
}

/// The volume called `name` of the DICOM file or series folder at `path` (its only volume without
/// a name), over (slice, row, column); with `slice`, that slice alone, over (row, column).
pub fn open(path: &Path, name: Option<&str>, slice: Option<i64>) -> Result<Plan> {
    let key = MemoKey::DicomVolume(
        path.to_owned(),
        name.map(str::to_owned),
        FileId::stat(path)?,
    );
    let index: Vec<Ax> = slice.map(Ax::Int).into_iter().collect();
    let plan = |v: &Volume| v.plan(path, &index, None, true);
    if let Some(v) = read_cache::memo_get::<Volume>(&key) {
        let p = plan(&v)?;
        if current(&p) {
            return Ok(p);
        }
        read_cache::invalidate(path);
    }
    let v = one(&Source::file(path), name)?;
    let p = plan(&v)?;
    // A file changed in the last moments could change again under the same identity.
    if v.files.iter().all(|h| h.id.is_some_and(|id| !is_racy(&id))) {
        let cost = v.files.len() * 1024;
        read_cache::memo(key, cost, || Ok(v))?;
    }
    Ok(p)
}

#[cfg(test)]
#[path = "dicom_one_tests.rs"]
mod tests;
