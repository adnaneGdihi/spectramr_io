//! The per-process reader cache: a byte-budgeted LRU of decoded compressed blocks (filtered HDF5
//! chunks a selection uses partly, the inflated `.nii.gz` stream, a compressed MetaImage or NRRD
//! body a selection uses partly), the open-file handles, both keyed by the file's identity, and
//! typed memos a reader derives from a file (`read_cache_memo`, under their own budget). This
//! module is the one owner of fork safety for reader state.
//!
//! - Uncompressed data is never cached: the OS page cache already holds it.
//! - A hit is a copy into the caller's buffer, never a view: the arrays handed to Python stay
//!   writeable and private, so a caller that mutates one cannot change the next read.
//! - Peak memory per process: output + `budget` + one block being decoded per reading thread.
//!   A block larger than the budget is decoded, used and dropped (`oversize`).
//! - The lock is held for map operations only; decoding runs outside it, so two threads that
//!   miss the same block both decode it and the first insert wins. A hit takes it once, a miss
//!   twice. One lookup per selection measured slower at 16 threads (perf plan P3).
//! - Fork: `pthread_atfork` takes the lock before `fork`, and the child empties both maps through
//!   the parked guard, so a child never inherits a held lock or the parent's handles and blocks.
//!   Only when registering the handlers failed does each call compare the pid instead.
//!
//! Eviction follows the configured policy (`read_cache_tier::policy`, Belady by default, which
//! without a loader schedule is exactly LRU); the item tier and the schedules live in
//! `read_cache_tier`, under this same lock and fork reset.
//!
//! Equivalence: bitwise against the uncached read, cold and warm, for every HDF5 layout and NIfTI
//! fixture of the reader tests (native/tests/test_read_cache.py). One exception: a compressed
//! MetaImage/NRRD body truncated after the selected plane raises cached, where uncached returns it.

use super::error::{Error, Result};
pub use super::read_cache_memo::{DEFAULT_MEMO_BUDGET, MemoKey, MemoStats};
use super::read_cache_store::Inner;
pub use super::read_cache_store::{Block, BlockKey, BodyKey, FileId, Handle, Stats};
use std::any::Any;
use std::cell::RefCell;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, Once, PoisonError};

static STATE: Mutex<Option<Inner>> = Mutex::new(None);
const UNSET: u64 = u64::MAX;
static BUDGET: AtomicU64 = AtomicU64::new(UNSET);
static MEMO_BUDGET: AtomicU64 = AtomicU64::new(UNSET);
static ATFORK: Once = Once::new();
static HOOKED: AtomicBool = AtomicBool::new(false);

thread_local! {
    static PARKED: RefCell<Option<MutexGuard<'static, Option<Inner>>>> = const { RefCell::new(None) };
}

extern "C" fn prepare() {
    let g = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    PARKED.with(|p| *p.borrow_mut() = Some(g));
}

extern "C" fn parent() {
    PARKED.with(|p| drop(p.borrow_mut().take()));
}

extern "C" fn child() {
    PARKED.with(|p| {
        if let Some(mut g) = p.borrow_mut().take() {
            *g = None;
        }
    });
}

/// The state of this process, emptied first when it was inherited across a fork.
pub(super) fn with<R>(f: impl FnOnce(&mut Inner) -> R) -> R {
    ATFORK.call_once(|| {
        // SAFETY: the handlers only lock, clear and unlock `STATE`; registering them has no
        // other precondition. A failed registration leaves the pid check below as the guard.
        let rc = unsafe { libc::pthread_atfork(Some(prepare), Some(parent), Some(child)) };
        HOOKED.store(rc == 0, Ordering::Release);
    });
    let mut g = STATE.lock().unwrap_or_else(PoisonError::into_inner);
    let inner = g.get_or_insert_with(Inner::new);
    // `getpid` is a syscall per call; with the handlers registered the child handler owns reset.
    if !HOOKED.load(Ordering::Acquire) && inner.pid != std::process::id() {
        *inner = Inner::new();
    }
    f(inner)
}

/// Set `slot` once: the first call wins; a different value later raises instead of silently
/// keeping the first. A forked child inherits its parent's value.
fn set_once(slot: &AtomicU64, what: &str, budget_bytes: u64) -> Result<()> {
    if budget_bytes == UNSET {
        return Err(Error::Value(format!("{what} budget is out of range")));
    }
    match slot.compare_exchange(UNSET, budget_bytes, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(()),
        Err(cur) if cur == budget_bytes => Ok(()),
        Err(cur) => Err(Error::Value(format!(
            "{what} of pid {} is already configured with {cur} bytes; \
             it cannot change to {budget_bytes} within a process",
            std::process::id()
        ))),
    }
}

/// Set this process's budget in bytes (0 = off), once (`set_once`).
pub fn configure(budget_bytes: u64) -> Result<()> {
    set_once(&BUDGET, "reader cache", budget_bytes)
}

/// Set this process's memo budget in bytes (0 = off), once (`set_once`).
pub fn configure_memo(budget_bytes: u64) -> Result<()> {
    set_once(&MEMO_BUDGET, "reader memo", budget_bytes)
}

/// The memo budget: the configured one, else [`DEFAULT_MEMO_BUDGET`].
pub fn memo_budget() -> u64 {
    match MEMO_BUDGET.load(Ordering::Relaxed) {
        UNSET => DEFAULT_MEMO_BUDGET,
        b => b,
    }
}

/// The memo of `key`: kept, or `build` run outside the lock and kept within the memo budget at
/// `cost_bytes`. Two threads that miss the same key both build, and both get the one value kept
/// first. A key holding a value of another type raises.
pub fn memo<T: Any + Send + Sync>(
    key: MemoKey,
    cost_bytes: usize,
    build: impl FnOnce() -> Result<T>,
) -> Result<Arc<T>> {
    let budget = memo_budget();
    let typed = |m: Arc<dyn Any + Send + Sync>| {
        m.downcast::<T>()
            .map_err(|_| Error::Value("a reader memo key holds a value of another type".into()))
    };
    if budget > 0
        && let Some(m) = with(|i| {
            let t = i.next();
            let m = i.memos.get(&key, t);
            if m.is_some() {
                i.memos.stats.hits += 1;
            }
            m
        })
    {
        return typed(m);
    }
    let fresh: Arc<dyn Any + Send + Sync> = Arc::new(build()?);
    if budget == 0 {
        return typed(fresh);
    }
    let kept = with(|i| {
        i.memos.stats.misses += 1;
        let t = i.next();
        i.memos.put(key, fresh, cost_bytes as u64, t, budget)
    });
    typed(kept)
}

/// The kept memo of `key`, counted as a hit, or `None` (counted as a miss) when absent, of another
/// type or the memo is off; nothing is built.
pub fn memo_get<T: Any + Send + Sync>(key: &MemoKey) -> Option<Arc<T>> {
    if memo_budget() == 0 {
        return None;
    }
    with(|i| {
        let t = i.next();
        let m = i.memos.get(key, t).and_then(|m| m.downcast::<T>().ok());
        if m.is_some() {
            i.memos.stats.hits += 1;
        } else {
            i.memos.stats.misses += 1;
        }
        m
    })
}

/// The memo counters, resident bytes and budget.
pub fn memo_stats() -> (MemoStats, u64, u64) {
    with(|i| (i.memos.stats, i.memos.bytes, memo_budget()))
}

/// The budget a filtered (chunked and compressed) HDF5 chunk, or the `.nii.gz` stream a slice is
/// read from, is cached under when this process configured none: the schema's `ram_budget_mb`
/// default (owner ruling, 2026-12-06).
pub const DEFAULT_CHUNK_BUDGET: u64 = 512 << 20;

/// The configured budget; 0 when off or never configured.
pub fn budget() -> u64 {
    match BUDGET.load(Ordering::Relaxed) {
        UNSET => 0,
        b => b,
    }
}

/// Whether the budget was set in this process (or inherited across a fork).
pub fn configured() -> bool {
    BUDGET.load(Ordering::Relaxed) != UNSET
}

/// The budget filtered HDF5 chunks and inflated `.nii.gz` streams are cached under: the
/// configured one, else the default.
pub fn chunk_budget() -> u64 {
    match BUDGET.load(Ordering::Relaxed) {
        UNSET => DEFAULT_CHUNK_BUDGET,
        b => b,
    }
}

/// The budget `key` is cached under: chunks and inflated streams follow [`chunk_budget`],
/// compressed bodies [`budget`].
pub fn budget_for(key: &BlockKey) -> u64 {
    match key {
        BlockKey::H5Chunk(..) | BlockKey::Inflated(_) => chunk_budget(),
        BlockKey::Body(..) => budget(),
    }
}

/// A cached block, counted as a hit; `None` when absent or the cache is off for `key`.
pub fn lookup(key: &BlockKey) -> Option<Block> {
    if budget_for(key) == 0 {
        return None;
    }
    let reader = super::read_cache_tier::current();
    with(|i| {
        let b = i.touch(key)?;
        i.stats.hits += 1;
        if let Some(r) = reader.filter(|r| i.plan.scheduled(r.0)) {
            i.note_user(key, r);
        }
        Some(b)
    })
}

/// The block for `key` after a lookup missed: decoded outside the lock, then counted as a miss
/// and kept within the budget under one lock.
fn fill(key: BlockKey, decode: impl FnOnce() -> Result<Vec<u8>>) -> Result<Block> {
    let budget = budget_for(&key);
    let b = decode().map(Arc::new);
    if budget > 0 {
        let reader = super::read_cache_tier::current();
        let policy = super::read_cache_tier::policy();
        with(|i| {
            i.stats.misses += 1;
            if let Some(r) = reader.filter(|r| i.plan.scheduled(r.0)) {
                i.note_user(&key, r);
            }
            if let Ok(b) = &b {
                i.insert(key, b.clone(), budget, policy);
            }
        });
    }
    b
}

/// The block for `key`: cached, or decoded outside the lock and kept within the budget. Only a
/// block the caller will read again belongs here (a chunk used partly, a whole gzip stream).
pub fn decoded(key: BlockKey, decode: impl FnOnce() -> Result<Vec<u8>>) -> Result<Block> {
    match lookup(&key) {
        Some(b) => Ok(b),
        None => fill(key, decode),
    }
}

/// Keep `bytes`, already decoded by the caller, as the block of `key` (counted as a miss).
pub fn keep(key: BlockKey, bytes: Vec<u8>) {
    let _ = fill(key, || Ok(bytes));
}

/// Drop every block, handle and memo of the file at `path`, whatever version of it was read.
pub fn invalidate(path: &Path) {
    let now = FileId::stat(path).ok();
    with(|i| {
        let old = i.by_path.remove(path);
        if let Some(old) = old {
            i.drop_file(old);
            i.memos.drop_file(path, Some(old));
        }
        if let Some(id) = now {
            i.drop_file(id);
        }
        i.memos.drop_file(path, now);
    });
}

/// The cached handle of file `id`.
pub fn handle(id: &FileId) -> Option<Handle> {
    with(|i| {
        let t = i.next();
        let (h, at) = i.handles.get_mut(id)?;
        *at = t;
        Some(h.clone())
    })
}

/// Keep `h` as the handle of `id` (read from `path`) unless one is there already, which wins and
/// is returned. At most `max_open` handles stay open; the least recently used is closed.
pub fn put_handle(path: &Path, id: FileId, h: Handle, max_open: usize) -> Handle {
    with(|i| {
        i.note_path(path, id);
        let t = i.next();
        let kept = i.handles.entry(id).or_insert((h, t)).0.clone();
        if i.handles.len() > max_open {
            let oldest = i
                .handles
                .iter()
                .min_by_key(|(_, (_, t))| *t)
                .map(|(k, _)| *k);
            oldest.map(|k| i.handles.remove(&k));
        }
        kept
    })
}

/// Record that `path` now names `id`, dropping what an older version of it left.
pub fn note_path(path: &Path, id: FileId) {
    with(|i| i.note_path(path, id));
}

pub fn close_handles() {
    with(|i| i.handles.clear());
}

pub fn open_handles() -> usize {
    with(|i| i.handles.len())
}

pub fn stats() -> Stats {
    with(|i| Stats {
        bytes_resident: i.bytes,
        budget_bytes: budget(),
        ..i.stats
    })
}
