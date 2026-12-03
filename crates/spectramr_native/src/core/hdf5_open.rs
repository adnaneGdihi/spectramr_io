//! The per-process cache of open HDF5 files, keyed like `h5_handle_cache` (path, inode, mtime,
//! size) so a rewritten file is reopened, and dropped wholesale in a forked worker.

use super::hdf5::{Error, Open, Result, fmt_err};
use hdf5_reader::storage::{Storage, StorageBuffer};
use hdf5_reader::{Hdf5File, OpenOptions};
use std::collections::HashMap;
use std::fs::File;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::sync::{Arc, Mutex};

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

type Key = (String, u64, i64, u64);

struct Cache {
    pid: u32,
    tick: u64,
    map: HashMap<Key, (Arc<Open>, u64)>,
}

static CACHE: Mutex<Option<Cache>> = Mutex::new(None);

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

/// The open file for `path`, reused per process while its inode, mtime and size are unchanged.
pub fn open(path: &str) -> Result<Arc<Open>> {
    let meta = std::fs::metadata(path).map_err(|e| Error::Io(format!("{path}: {e}")))?;
    let key = (
        path.to_string(),
        meta.ino(),
        meta.mtime() * 1_000_000_000 + meta.mtime_nsec(),
        meta.size(),
    );
    let mut guard = CACHE.lock().map_err(fmt_err)?;
    let pid = std::process::id();
    // A forked worker drops what it inherited: those handles belong to the parent.
    let cache = guard.get_or_insert_with(|| Cache {
        pid,
        tick: 0,
        map: HashMap::new(),
    });
    if cache.pid != pid {
        *cache = Cache {
            pid,
            tick: 0,
            map: HashMap::new(),
        };
    }
    cache.tick += 1;
    let tick = cache.tick;
    if let Some((h, t)) = cache.map.get_mut(&key) {
        *t = tick;
        return Ok(h.clone());
    }
    let file = Arc::new(File::open(path).map_err(|e| Error::Io(format!("{path}: {e}")))?);
    let storage = Arc::new(Pread(file.clone(), meta.size()));
    let opts = OpenOptions::default().with_chunk_cache_bytes(0);
    let h5 = Hdf5File::from_storage_with_options(storage, opts)
        .map_err(|e| Error::Io(format!("{path}: not a readable HDF5 file: {e}")))?;
    let sb = h5.superblock();
    // h5py refuses a file shorter than the end-of-file address its superblock records.
    if sb.base_address.saturating_add(sb.eof_address) > meta.size() {
        return Err(Error::Io(format!(
            "{path}: truncated file: size {} < stored eof {}",
            meta.size(),
            sb.base_address.saturating_add(sb.eof_address)
        )));
    }
    let handle = Arc::new(Open::new(file, h5));
    cache.map.insert(key, (handle.clone(), tick));
    if cache.map.len() > max_open() {
        let oldest = cache
            .map
            .iter()
            .min_by_key(|(_, (_, t))| *t)
            .map(|(k, _)| k.clone());
        oldest.map(|k| cache.map.remove(&k));
    }
    Ok(handle)
}

pub fn close_all() {
    if let Ok(mut g) = CACHE.lock() {
        *g = None;
    }
}

pub fn open_count() -> usize {
    let pid = std::process::id();
    CACHE
        .lock()
        .ok()
        .and_then(|g| g.as_ref().filter(|c| c.pid == pid).map(|c| c.map.len()))
        .unwrap_or(0)
}
