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

/// The kernel cuts one hint to the larger of the device's read-ahead and I/O sizes and still
/// reports success (1 MiB of a 64 MiB hint on NFS), so a range is hinted in pieces of the default
/// read-ahead size.
const PIECE: u64 = 128 << 10;

/// `(offset, length)` of the hints that cover `len` bytes from `off`.
fn pieces(off: u64, len: u64) -> impl Iterator<Item = (u64, u64)> {
    (0..len.div_ceil(PIECE)).map(move |k| (off + k * PIECE, PIECE.min(len - k * PIECE)))
}

fn willneed(f: &File, off: u64, len: u64) -> Result<()> {
    if off
        .checked_add(len)
        .is_none_or(|end| libc::off_t::try_from(end).is_err())
    {
        return Err(Error::Value(
            "advised range exceeds the file offset range".into(),
        ));
    }
    for (o, l) in pieces(off, len) {
        // SAFETY: a plain syscall on an open descriptor; it reads no memory of ours.
        let rc = unsafe {
            libc::posix_fadvise(
                f.as_raw_fd(),
                o as libc::off_t,
                l as libc::off_t,
                libc::POSIX_FADV_WILLNEED,
            )
        };
        if rc != 0 {
            return Err(Error::Io(format!(
                "posix_fadvise: {}",
                std::io::Error::from_raw_os_error(rc)
            )));
        }
    }
    Ok(())
}

/// Keeps a window of hints ahead of a reader that hops forward through `file`, whose short reads
/// never start the kernel's own read-ahead.
pub(super) struct Window<'a> {
    file: &'a File,
    hinted: u64,
    end: u64,
}

impl<'a> Window<'a> {
    const AHEAD: u64 = 8 << 20;

    pub(super) fn new(file: &'a File, start: u64, end: u64) -> Self {
        Window {
            file,
            hinted: start,
            end,
        }
    }

    /// Call before reading at `pos`. A refused hint is ignored: the read itself reports errors.
    pub(super) fn advance(&mut self, pos: u64) {
        let from = self.hinted.max(pos);
        let to = pos.saturating_add(Self::AHEAD).min(self.end);
        if to >= from.saturating_add(PIECE) || (to == self.end && to > from) {
            let _ = willneed(self.file, from, to - from);
            self.hinted = to;
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hints_cover_the_range_in_pieces_the_kernel_honours() {
        for (off, len) in [(0, 0), (5, 1), (7, PIECE), (3, 64 * PIECE + 9)] {
            let mut at = off;
            for (o, l) in pieces(off, len) {
                assert_eq!(o, at);
                assert!(l > 0 && l <= PIECE);
                at += l;
            }
            assert_eq!(at, off + len);
        }
    }

    #[test]
    fn the_window_stays_ahead_and_inside_the_range() {
        let file = File::open(std::env::current_exe().unwrap()).unwrap();
        let end = 3 * Window::AHEAD;
        let mut w = Window::new(&file, 100, end);
        for pos in (100..end).step_by(57_152) {
            w.advance(pos);
            assert!(w.hinted <= end);
            assert!(w.hinted + PIECE > (pos + Window::AHEAD).min(end));
        }
        assert_eq!(w.hinted, end);
    }
}
