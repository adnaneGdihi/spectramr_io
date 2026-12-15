//! Read-ahead from the loader schedule: while batch `k` is served, the items of the next `depth`
//! batches that the item tier does not hold are hinted to the kernel (`posix_fadvise(WILLNEED)`
//! through their family's `advise`), so their stored bytes are fetched while workers decode the
//! current batch. A hint warms the page cache and changes no value.
//!
//! - Depth: `configure_readahead(batches)`, 0 = off (the default). The first call wins; a different
//!   value later raises, as the other reader-cache knobs do.
//! - Each batch is hinted once per pass (`Claim`), whichever worker reaches it first.
//! - A hint that fails (a vanished file, an unsupported filesystem) is counted, never raised: the
//!   read that follows reports the real error. A job that panics is counted once in `failed`, and
//!   the hint thread lives on to run the next.
//! - Fork: `read_cache`'s handlers, the one owner of fork safety, hold the hint lock across `fork`
//!   and empty it in the child, which then spawns its own thread on its first `submit`.

use super::error::{Error, Result};
use super::read_cache;
use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, MutexGuard, PoisonError, mpsc};

const UNSET: u64 = u64::MAX;
static DEPTH: AtomicU64 = AtomicU64::new(UNSET);
static HINTED: AtomicU64 = AtomicU64::new(0);
static BYTES: AtomicU64 = AtomicU64::new(0);
static FAILED: AtomicU64 = AtomicU64::new(0);
static NANOS: AtomicU64 = AtomicU64::new(0);

/// Set this process's read-ahead depth in batches (0 = off).
pub fn configure_readahead(batches: u64) -> Result<()> {
    if batches == UNSET {
        return Err(Error::Value("read-ahead depth is out of range".into()));
    }
    match DEPTH.compare_exchange(UNSET, batches, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(()),
        Err(cur) if cur == batches => Ok(()),
        Err(cur) => Err(Error::Value(format!(
            "read-ahead depth of pid {} is already {cur} batches; it cannot change to {batches} \
             within a process",
            std::process::id()
        ))),
    }
}

/// The read-ahead depth in batches; 0 when off or unconfigured.
pub fn readahead() -> usize {
    match DEPTH.load(Ordering::Relaxed) {
        UNSET => 0,
        d => d as usize,
    }
}

type Job = Box<dyn FnOnce() + Send>;
type Slot = Option<(u32, mpsc::Sender<Job>)>;

/// The hint thread of this process: its pid and the sender of its queue.
static WORKER: Mutex<Slot> = Mutex::new(None);

thread_local! {
    static PARKED: RefCell<Option<MutexGuard<'static, Slot>>> = const { RefCell::new(None) };
}

fn lock() -> MutexGuard<'static, Slot> {
    WORKER.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Before `fork` (from `read_cache`'s prepare handler): hold the hint lock.
pub(super) fn fork_prepare() {
    let g = lock();
    PARKED.with(|p| *p.borrow_mut() = Some(g));
}

/// After `fork`, in the parent: release it.
pub(super) fn fork_parent() {
    PARKED.with(|p| drop(p.borrow_mut().take()));
}

/// After `fork`, in the child: forget the parent's thread and release the lock. The sender is
/// leaked, not dropped, since dropping it would touch a channel the parent's thread may hold.
pub(super) fn fork_child() {
    PARKED.with(|p| {
        if let Some(mut g) = p.borrow_mut().take() {
            std::mem::forget(g.take());
        }
    });
}

fn run(job: Job) {
    if catch_unwind(AssertUnwindSafe(job)).is_err() {
        FAILED.fetch_add(1, Ordering::Relaxed);
    }
}

fn spawn() -> Option<mpsc::Sender<Job>> {
    let (tx, rx) = mpsc::channel::<Job>();
    std::thread::Builder::new()
        .name("spectramr-readahead".into())
        .spawn(move || rx.into_iter().for_each(run))
        .ok()?;
    Some(tx)
}

/// Run `job` on the hint thread, so a loader worker never waits on a hint. A thread that is gone
/// is spawned again; a job no thread can take is counted in `failed` and dropped, since a hint is
/// never needed for a correct read.
pub fn submit(job: Job) {
    read_cache::hook_fork();
    let pid = std::process::id();
    let mut w = lock();
    let mut job = job;
    for _ in 0..2 {
        if w.as_ref().map(|x| x.0) != Some(pid) {
            // Unhooked fallback: a slot inherited across a fork is leaked, as `fork_child` does.
            std::mem::forget(w.take());
            match spawn() {
                Some(tx) => *w = Some((pid, tx)),
                None => break,
            }
        }
        let Some((_, tx)) = w.as_ref() else { break };
        match tx.send(job) {
            Ok(()) => return,
            Err(mpsc::SendError(j)) => {
                job = j;
                *w = None;
            }
        }
    }
    FAILED.fetch_add(1, Ordering::Relaxed);
}

/// Wait until every job submitted before this call has run; at once when there is no hint thread.
pub fn flush() {
    let (tx, rx) = mpsc::sync_channel::<()>(1);
    let sent = match lock().as_ref() {
        Some((pid, s)) if *pid == std::process::id() => s
            .send(Box::new(move || {
                let _ = tx.send(());
            }))
            .is_ok(),
        _ => false,
    };
    if sent {
        let _ = rx.recv();
    }
}

#[cfg(test)]
pub(super) fn hold_lock_for_test() -> MutexGuard<'static, Slot> {
    lock()
}

/// Run one hint and count it: its time, the bytes it covered, or its failure.
pub fn hint(f: impl FnOnce() -> Result<u64>) {
    let t = std::time::Instant::now();
    let r = f();
    NANOS.fetch_add(t.elapsed().as_nanos() as u64, Ordering::Relaxed);
    match &r {
        Ok(n) => {
            HINTED.fetch_add(1, Ordering::Relaxed);
            BYTES.fetch_add(*n, Ordering::Relaxed);
        }
        Err(_) => {
            FAILED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Items hinted, bytes hinted, hints failed, ns spent hinting.
pub fn stats() -> (u64, u64, u64, u64) {
    (
        HINTED.load(Ordering::Relaxed),
        BYTES.load(Ordering::Relaxed),
        FAILED.load(Ordering::Relaxed),
        NANOS.load(Ordering::Relaxed),
    )
}

/// Which batches of one pass have been hinted: the first not yet claimed.
#[derive(Default)]
pub struct Claim(AtomicUsize);

impl Claim {
    /// Batch `k` is being served: the batches up to `k + depth` (below `jobs`) not claimed yet,
    /// now claimed by the caller.
    pub fn take(&self, k: usize, depth: usize, jobs: usize) -> std::ops::Range<usize> {
        let end = (k + depth + 1).min(jobs);
        let start = self.0.fetch_max(end, Ordering::SeqCst).max(k + 1);
        start..end.max(start)
    }
}
