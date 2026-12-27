//! The read of one volume for a dataset: a whole volume, or one slice of it at the cost of that
//! slice. The first slice read of a volume parses the headers of its folder once per process; the
//! ordered headers are kept in the reader cache (`MemoKey::DicomVolume`), so the next slice costs a
//! `stat` of the folder, a `stat` of the slice's file and one read of its pixels.
//!
//! A kept volume is used only while the folder's identity and that of every picked file are the
//! ones its headers were read under; otherwise the folder is read again. A whole-volume read keeps
//! nothing here and checks every file, as `dicom_series.rs` does. Nothing is written to disk, so any
//! number of processes may read one folder.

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

fn slice_of(path: &Path, name: Option<&str>, k: i64) -> Result<Plan> {
    let key = MemoKey::DicomVolume(
        path.to_owned(),
        name.map(str::to_owned),
        FileId::stat(path)?,
    );
    let plan = |v: &Volume| v.plan(path, &[Ax::Int(k)], None, true);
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

/// The volume called `name` of the DICOM file or series folder at `path` (its only volume without
/// a name), over (slice, row, column); with `slice`, that slice alone, over (row, column).
pub fn open(path: &Path, name: Option<&str>, slice: Option<i64>) -> Result<Plan> {
    match slice {
        Some(k) => slice_of(path, name, k),
        None => one(&Source::file(path), name)?.plan(path, &[], None, true),
    }
}

#[cfg(test)]
#[path = "dicom_one_tests.rs"]
mod tests;
