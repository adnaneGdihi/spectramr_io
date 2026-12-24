//! Read-ahead hints: `posix_fadvise(WILLNEED)` on the stored bytes a later read will touch, so the
//! kernel (or the NFS client) starts fetching them while the caller does other work. A hint moves no
//! data into the caller and changes no value; it only warms the page cache. The loader, which knows
//! the access order, issues it for the next scheduled miss.
//!
//! HDF5: the chunks (or the contiguous span) of one box selection, adjacent ranges merged. Any
//! other file: the whole file.

use super::error::{Error, Result};
use super::hdf5::Layout;
use super::hdf5_prefetch::{chunk_box, grid};
use super::hdf5_source::Hdf5Source;
use super::reader::Reader;
use super::select::Selector;
use super::staged;
use std::fs::File;
use std::os::unix::io::AsRawFd;
use std::path::Path;

fn willneed(f: &File, off: u64, len: u64) -> Result<()> {
    let (Ok(o), Ok(l)) = (libc::off_t::try_from(off), libc::off_t::try_from(len)) else {
        return Err(Error::Value(
            "advised range exceeds the file offset range".into(),
        ));
    };
    // SAFETY: a plain syscall on an open descriptor; it reads no memory of ours.
    let rc = unsafe { libc::posix_fadvise(f.as_raw_fd(), o, l, libc::POSIX_FADV_WILLNEED) };
    match rc {
        0 => Ok(()),
        e => Err(Error::Io(format!(
            "posix_fadvise: {}",
            std::io::Error::from_raw_os_error(e)
        ))),
    }
}

/// Hints the whole of `path`; returns the bytes hinted.
pub fn advise_file(path: &Path) -> Result<u64> {
    let f = staged::open(path)?;
    let len = f.metadata()?.len();
    willneed(&f, 0, len)?;
    Ok(len)
}

/// Hints the stored bytes of the box `sel` of an HDF5 dataset; returns the bytes hinted.
pub fn advise_hdf5(path: &Path, sel: &Selector) -> Result<u64> {
    let src = Hdf5Source::open(path, sel)?;
    let (file, plan, dims) = src.parts();
    let es = plan.elem.size() as u64;
    let mut ranges: Vec<(u64, u64)> = match &plan.layout {
        Layout::Contiguous(Some(at), size) => vec![(*at, *size)],
        Layout::Chunked { dims: cd, entries } => {
            let start: Vec<u64> = dims.iter().map(|d| d.start).collect();
            let count: Vec<u64> = dims.iter().map(|d| d.count).collect();
            if count.contains(&0) {
                return Ok(0);
            }
            let first: Vec<u64> = start.iter().zip(cd).map(|(s, c)| s / c).collect();
            let last: Vec<u64> = (0..cd.len())
                .map(|k| (start[k] + count[k] - 1) / cd[k])
                .collect();
            let raw = cd.iter().product::<u64>() * es;
            grid(&first, &last)
                .filter_map(|c| entries.get(&chunk_box(&c, cd, &start, &count).origin))
                .map(|e| {
                    (
                        e.address,
                        if plan.filters.is_empty() { raw } else { e.size },
                    )
                })
                .collect()
        }
        _ => Vec::new(),
    };
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (a, n) in ranges {
        match merged.last_mut() {
            Some((b, m)) if *b + *m >= a => *m = (*m).max(a + n - *b),
            _ => merged.push((a, n)),
        }
    }
    for &(a, n) in &merged {
        willneed(file, a, n)?;
    }
    Ok(merged.iter().map(|r| r.1).sum())
}
