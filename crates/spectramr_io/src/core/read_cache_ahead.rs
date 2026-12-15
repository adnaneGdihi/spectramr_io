//! Read-ahead from the loader schedule: while batch `k` is served, the items of the next `depth`
//! batches that the item tier does not hold are hinted to the kernel (`posix_fadvise(WILLNEED)`
//! through their family's `advise`), so their stored bytes are fetched while workers decode the
//! current batch. A hint warms the page cache and changes no value.
//!
//! - Depth: `configure_readahead(batches)`, 0 = off (the default). The first call wins; a different
//!   value later raises, as the other reader-cache knobs do.
//! - Each batch is hinted once per pass (`Claim`), whichever worker reaches it first.
//! - A hint that fails (a vanished file, an unsupported filesystem) is counted, never raised: the
//!   read that follows reports the real error.

use super::error::{Error, Result};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError, mpsc};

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

/// The hint thread of this process (re-spawned in a forked child, which inherits no thread).
static WORKER: Mutex<Option<(u32, mpsc::Sender<Job>)>> = Mutex::new(None);

/// Run `job` on the hint thread, so a loader worker never waits on a hint. If the thread cannot
/// be spawned the job is dropped: a hint is never needed for a correct read.
pub fn submit(job: Job) {
    let pid = std::process::id();
    let mut w = WORKER.lock().unwrap_or_else(PoisonError::into_inner);
    if w.as_ref().map(|x| x.0) != Some(pid) {
        let (tx, rx) = mpsc::channel::<Job>();
        let spawned = std::thread::Builder::new()
            .name("spectramr-readahead".into())
            .spawn(move || rx.into_iter().for_each(|j| j()));
        if spawned.is_err() {
            return;
        }
        *w = Some((pid, tx));
    }
    if let Some((_, tx)) = w.as_ref() {
        let _ = tx.send(job);
    }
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
