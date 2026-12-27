//! Where a data file's bytes are read from: its path, or the finished node-local copy registered
//! for that path. Every reader opens its files through [`open`] (`staged_tests` scans for others),
//! so a copy registered in the middle of a pass serves the next open and no path in a dataset
//! index changes.
//!
//! - Identity: a copy answers for its source. [`source_id`] gives a descriptor of a copy the
//!   source's `FileId`, so blocks and memos keyed by it survive the switch.
//! - Trust: each open compares the source's `FileId` with the one taken before the copy, and the
//!   copy's descriptor with the copy that was registered. A changed source, or a copy that is
//!   missing or replaced, drops the entry, is counted, and the source is read.
//! - Cost: one atomic load and one add while nothing is registered; else a map lookup and one `stat`.
//! - Fork: `read_cache`'s handlers hold the table's lock across `fork`; the child keeps the entries,
//!   which name files and hold no descriptor.

use super::error::{Error, Result};
use super::read_cache;
use super::read_cache_store::FileId;
use std::cell::RefCell;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError};

#[derive(Clone)]
struct Copy {
    at: PathBuf,
    source: FileId,
    copy: FileId,
}

#[derive(Default)]
struct Table {
    copies: HashMap<PathBuf, Copy>,
    /// Each copy ever registered by `(dev, ino)`, as `(copy, source)`: a descriptor may outlive its
    /// entry, and an inode may be reused, so the copy is compared in full.
    sources: HashMap<(u64, u64), (FileId, FileId)>,
}

/// What the table did since the process started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub entries: usize,
    pub served: u64,
    /// Opens of a file at its own path.
    pub source: u64,
    pub vanished: u64,
    pub stale: u64,
}

static TABLE: Mutex<Option<Table>> = Mutex::new(None);
/// Copies ever registered: 0 lets [`open`] skip the lock.
static REGISTERED: AtomicUsize = AtomicUsize::new(0);
static SERVED: AtomicU64 = AtomicU64::new(0);
static SOURCE: AtomicU64 = AtomicU64::new(0);
static VANISHED: AtomicU64 = AtomicU64::new(0);
static STALE: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static PARKED: RefCell<Option<MutexGuard<'static, Option<Table>>>> = const { RefCell::new(None) };
}

fn lock() -> MutexGuard<'static, Option<Table>> {
    TABLE.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Before `fork` (from `read_cache`'s prepare handler): hold the table's lock.
pub(super) fn fork_prepare() {
    let g = lock();
    PARKED.with(|p| *p.borrow_mut() = Some(g));
}

/// After `fork`, in the parent and in the child: release it.
pub(super) fn fork_release() {
    PARKED.with(|p| drop(p.borrow_mut().take()));
}

fn active() -> bool {
    REGISTERED.load(Ordering::Acquire) != 0
}

fn same_copy(a: &FileId, b: &FileId) -> bool {
    // Not `ctime`: a chmod or a link of the copy leaves its bytes alone.
    (a.dev, a.ino, a.size, a.mtime_ns) == (b.dev, b.ino, b.size, b.mtime_ns)
}

/// The identity of `source`, to take before it is copied. Refuses a file changed so recently that a
/// rewrite during the copy could leave the same identity (`read_cache::is_racy`).
pub fn identity(source: &Path) -> Result<FileId> {
    let id = FileId::stat(source)?;
    if read_cache::is_racy(&id) {
        return Err(Error::Value(format!(
            "{} changed less than {} s ago, so a change during its copy could go unseen",
            source.display(),
            read_cache::RACY_NS / 1_000_000_000
        )));
    }
    Ok(id)
}

/// Serve `source` from the finished copy `at` from now on. `taken` is the source's identity from
/// before the copy was made; a source that no longer has it is refused.
pub fn register(source: &Path, at: &Path, taken: FileId) -> Result<()> {
    let now = FileId::stat(source)?;
    if now != taken {
        return Err(Error::Value(format!(
            "{} changed while it was copied to {}",
            source.display(),
            at.display()
        )));
    }
    let copy = FileId::of_meta(&std::fs::metadata(at)?);
    if copy.size != taken.size {
        return Err(Error::Value(format!(
            "{} holds {} of the {} bytes of {}",
            at.display(),
            copy.size,
            taken.size,
            source.display()
        )));
    }
    read_cache::hook_fork();
    let mut g = lock();
    let t = g.get_or_insert_with(Table::default);
    t.sources.insert((copy.dev, copy.ino), (copy, taken));
    let at = at.to_owned();
    let entry = Copy {
        at,
        source: taken,
        copy,
    };
    t.copies.insert(source.to_owned(), entry);
    REGISTERED.fetch_add(1, Ordering::Release);
    Ok(())
}

/// Whether a copy of `path` is registered.
pub fn has(path: &Path) -> bool {
    active() && lock().as_ref().is_some_and(|t| t.copies.contains_key(path))
}

/// Read every file from its own path again, and close the handles kept on copies (and on every other
/// file); the counters stay.
pub fn clear() {
    if let Some(t) = lock().as_mut() {
        t.copies.clear();
    }
    read_cache::close_handles();
}

fn drop_entry(path: &Path, counter: &AtomicU64) {
    let gone = lock().as_mut().and_then(|t| t.copies.remove(path));
    if gone.is_some() {
        counter.fetch_add(1, Ordering::Relaxed);
    }
}

fn copy_of(path: &Path) -> Option<File> {
    let entry = lock().as_ref()?.copies.get(path)?.clone();
    if FileId::stat(path).ok()? != entry.source {
        drop_entry(path, &STALE);
        return None;
    }
    let opened = File::open(&entry.at).ok().filter(|f| {
        f.metadata()
            .is_ok_and(|m| same_copy(&FileId::of_meta(&m), &entry.copy))
    });
    match opened {
        Some(_) => SERVED.fetch_add(1, Ordering::Relaxed),
        None => {
            drop_entry(path, &VANISHED);
            0
        }
    };
    opened
}

/// `path` opened for reading: its registered copy when that is still good, else the file itself.
pub fn open(path: &Path) -> std::io::Result<File> {
    if active()
        && let Some(f) = copy_of(path)
    {
        return Ok(f);
    }
    SOURCE.fetch_add(1, Ordering::Relaxed);
    File::open(path)
}

/// The whole of `path`, through [`open`].
pub fn read(path: &Path) -> std::io::Result<Vec<u8>> {
    let mut f = open(path)?;
    let mut out = Vec::with_capacity(f.metadata()?.len() as usize);
    f.read_to_end(&mut out)?;
    Ok(out)
}

/// All of `file`, `what` in the error when it is longer than `max` bytes.
pub fn read_bounded(file: File, max: u64, what: &str) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    file.take(max + 1).read_to_end(&mut out)?;
    if out.len() as u64 > max {
        return Err(Error::Value(format!("{what} is larger than {max} bytes")));
    }
    Ok(out)
}

/// `id`, or the identity of the source when `id` is a registered copy's.
pub fn source_id(id: FileId) -> FileId {
    if !active() {
        return id;
    }
    let g = lock();
    match g.as_ref().and_then(|t| t.sources.get(&(id.dev, id.ino))) {
        Some((copy, source)) if same_copy(copy, &id) => *source,
        _ => id,
    }
}

pub fn stats() -> Stats {
    Stats {
        entries: lock().as_ref().map_or(0, |t| t.copies.len()),
        served: SERVED.load(Ordering::Relaxed),
        source: SOURCE.load(Ordering::Relaxed),
        vanished: VANISHED.load(Ordering::Relaxed),
        stale: STALE.load(Ordering::Relaxed),
    }
}
