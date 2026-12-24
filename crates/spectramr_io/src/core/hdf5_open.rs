//! Opening an HDF5 file: one descriptor, its metadata parsed once and kept in `read_cache` under
//! the file's identity (from `fstat` on that descriptor), so a rewritten file is reopened. A handle
//! on the source is replaced once a copy of it is registered (`staged`).

use super::hdf5::{Error, Open, Result};
use super::read_cache::{self, FileId};
use super::staged;
use hdf5_reader::storage::{Storage, StorageBuffer};
use hdf5_reader::{Hdf5File, OpenOptions};
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::Path;
use std::sync::Arc;

/// One fd per open file: the library reads metadata through it, `hdf5_data` reads data with pread.
struct Pread(Arc<File>, u64);

impl Storage for Pread {
    fn len(&self) -> u64 {
        self.1
    }
    fn read_range(&self, offset: u64, len: usize) -> hdf5_reader::error::Result<StorageBuffer> {
        let end = offset
            .checked_add(len as u64)
            .filter(|&e| e <= self.1)
            .ok_or_else(|| {
                hdf5_reader::error::Error::InvalidData(format!(
                    "read {offset}+{len} past EOF {}",
                    self.1
                ))
            })?;
        let mut buf = vec![0u8; (end - offset) as usize];
        self.0.read_exact_at(&mut buf, offset)?;
        Ok(StorageBuffer::from_vec(buf))
    }
}

/// Handles kept per process, sized like `h5_handle_cache.MAX_OPEN_FILES` (soft RLIMIT_NOFILE / 8).
pub fn max_open() -> usize {
    let mut lim = libc::rlimit {
        rlim_cur: 0,
        rlim_max: 0,
    };
    // SAFETY: getrlimit only writes the struct it is handed.
    let ok = unsafe { libc::getrlimit(libc::RLIMIT_NOFILE, &mut lim) } == 0;
    if !ok || lim.rlim_cur == libc::RLIM_INFINITY {
        4096
    } else {
        (lim.rlim_cur as usize / 8).clamp(16, 4096)
    }
}

/// The open file for `path`, reused per process while the file's identity is unchanged.
pub fn open(path: &str) -> Result<Arc<Open>> {
    if let Some(open) = cached(path) {
        return Ok(open);
    }
    let fresh = Arc::new(fresh(path)?);
    let kept = read_cache::put_handle(Path::new(path), fresh.id, fresh.clone(), max_open());
    Ok(kept.downcast::<Open>().unwrap_or(fresh))
}

/// The open file for a metadata probe: the cached handle when one exists, else a handle that
/// closes when the probe drops it, so a probe never leaves the file open.
pub fn open_probe(path: &str) -> Result<Arc<Open>> {
    match cached(path) {
        Some(open) => Ok(open),
        None => Ok(Arc::new(fresh(path)?)),
    }
}

fn cached(path: &str) -> Option<Arc<Open>> {
    let id = FileId::stat(Path::new(path)).ok()?;
    let open = read_cache::handle(&id)?.downcast::<Open>().ok()?;
    if !open.staged && staged::has(Path::new(path)) {
        read_cache::drop_handle(&id);
        return None;
    }
    Some(open)
}

fn fresh(path: &str) -> Result<Open> {
    let file = staged::open(Path::new(path)).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let meta = file
        .metadata()
        .map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let file = Arc::new(file);
    let storage = Arc::new(Pread(file.clone(), meta.size()));
    let opts = OpenOptions::default().with_chunk_cache_bytes(0);
    let h5 = Hdf5File::from_storage_with_options(storage, opts)
        .map_err(|e| Error::Io(format!("{path}: not a readable HDF5 file: {e}")))?;
    let sb = h5.superblock();
    // h5py refuses a file shorter than the end-of-file address its superblock records. That
    // address is absolute, also behind a userblock (h5py and MATLAB v7.3 write it so).
    if sb.eof_address > meta.size() {
        return Err(Error::Io(format!(
            "{path}: truncated file: size {} < stored eof {}",
            meta.size(),
            sb.eof_address
        )));
    }
    let here = FileId::of_meta(&meta);
    let id = staged::source_id(here);
    Ok(Open::new(file, h5, id, id != here))
}

pub fn close_all() {
    read_cache::close_handles();
}

pub fn open_count() -> usize {
    read_cache::open_handles()
}
