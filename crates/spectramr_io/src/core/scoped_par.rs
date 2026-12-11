//! Fork-safe data parallelism for the readers: threads exist only for the duration of one call.
//!
//! A forked DataLoader worker inherits a rayon pool whose threads did not survive the fork, so
//! `par_iter` hangs in the child. Scoped threads are created and joined inside the call, so there is
//! no pool state to inherit. Workers set `RAYON_NUM_THREADS=1`, which this honours, so they run inline.
//! Every parallel kernel of the library runs here; none uses the global rayon pool.
//! The one long-lived exception is [`Ordered`] (`scoped_par_pool.rs`): the loader's worker
//! threads, which live for one pass and run every kernel they call inline.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::thread;

/// The count `set_threads` chose (0: `RAYON_NUM_THREADS`, else all cores), and whether a
/// parallel call has run, after which the count is fixed for the process.
static CHOSEN: AtomicUsize = AtomicUsize::new(0);
static FIXED: AtomicBool = AtomicBool::new(false);

/// Fix the thread count of every later call (0: `RAYON_NUM_THREADS`, else all cores). Only
/// before the first parallel call, and only once: a later call raises instead of resizing.
pub fn set_threads(n: usize) -> Result<(), String> {
    if FIXED.swap(true, Ordering::SeqCst) {
        return Err(
            "thread count already initialised by an earlier call; set it once, first".into(),
        );
    }
    CHOSEN.store(n, Ordering::SeqCst);
    Ok(())
}

thread_local! {
    /// Set on [`Ordered`]'s workers: the pool is the parallelism, so their kernels run inline.
    static IN_POOL: Cell<bool> = const { Cell::new(false) };
}

#[path = "scoped_par_pool.rs"]
mod pool;
pub use pool::{Ordered, Panicked};

/// `RAYON_NUM_THREADS` that is set but not a non-negative integer.
#[derive(Debug)]
pub struct BadThreads(pub String);

/// `RAYON_NUM_THREADS` parsed as rayon parses it, except that a value rayon would silently
/// replace by its default is an error. Unset or 0 is `None`: rayon documents 0 as its default.
pub fn env_threads() -> Result<Option<usize>, BadThreads> {
    parse_threads(std::env::var_os("RAYON_NUM_THREADS").as_deref())
}

fn parse_threads(v: Option<&std::ffi::OsStr>) -> Result<Option<usize>, BadThreads> {
    let Some(v) = v else {
        return Ok(None);
    };
    let s = v.to_string_lossy();
    match s.parse::<usize>() {
        Ok(0) => Ok(None),
        Ok(n) => Ok(Some(n)),
        Err(_) => Err(BadThreads(format!(
            "RAYON_NUM_THREADS={s:?} is not a thread count (a non-negative integer; 0 means all cores)"
        ))),
    }
}

/// Threads one call may use: the `set_threads` count, else `RAYON_NUM_THREADS` when positive,
/// else the logical cores. The first call fixes the choice.
pub fn threads() -> Result<usize, BadThreads> {
    if IN_POOL.with(Cell::get) {
        return Ok(1);
    }
    FIXED.store(true, Ordering::SeqCst);
    current()
}

/// [`threads`] without fixing the choice, for one-off work (an index build) that must leave
/// `set_threads` callable afterwards.
pub fn unpinned() -> Result<usize, BadThreads> {
    if IN_POOL.with(Cell::get) {
        return Ok(1);
    }
    current()
}

/// [`threads`] without fixing the choice (for reporting it).
pub fn current() -> Result<usize, BadThreads> {
    match CHOSEN.load(Ordering::SeqCst) {
        0 => Ok(env_threads()?.unwrap_or_else(cores)),
        n => Ok(n),
    }
}

/// Logical cores, read once: `available_parallelism` re-reads the cgroup files on every call
/// (about 20 us), which is several times a small kernel call.
fn cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// A worker's panic, re-raised on the calling thread with its original payload.
fn joined<T>(r: thread::Result<T>) -> T {
    r.unwrap_or_else(|p| std::panic::resume_unwind(p))
}

/// Below this many bytes of work a call runs inline; threads cost ~20 us to start.
pub const PAR_MIN_BYTES: usize = 1 << 20;

/// The threads a call touching `bytes` of memory should use: 1 below [`PAR_MIN_BYTES`], else
/// `threads` (at least 1).
pub fn threads_for(bytes: usize, threads: usize) -> usize {
    if bytes < PAR_MIN_BYTES {
        1
    } else {
        threads.max(1)
    }
}

/// `f` over `x` cut into at most `n` contiguous runs, results in run order.
pub fn map_runs<I: Sync, O: Send>(x: &[I], n: usize, f: impl Fn(&[I]) -> O + Sync) -> Vec<O> {
    let n = n.min(x.len()).max(1);
    if n == 1 {
        return vec![f(x)];
    }
    thread::scope(|s| {
        let hs: Vec<_> = x
            .chunks(x.len().div_ceil(n))
            .map(|c| s.spawn(|| f(c)))
            .collect();
        hs.into_iter().map(|h| joined(h.join())).collect()
    })
}

/// `f` over every item in order, split into contiguous runs; the first error in item order wins.
pub fn try_map<I: Sync, O: Send, E: Send + From<BadThreads>>(
    items: &[I],
    f: impl Fn(&I) -> Result<O, E> + Sync,
) -> Result<Vec<O>, E> {
    let n = threads()?.min(items.len()).max(1);
    if n == 1 {
        return items.iter().map(&f).collect();
    }
    let run = items.len().div_ceil(n);
    let parts: Vec<Result<Vec<O>, E>> = thread::scope(|s| {
        let hs: Vec<_> = items
            .chunks(run)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Result<Vec<O>, E>>()))
            .collect();
        hs.into_iter().map(|h| joined(h.join())).collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// `f` over owned items (disjoint `&mut` windows, say) on at most `n` threads, cut into
/// contiguous runs; the first error in item order wins.
pub fn try_for_each_owned<I: Send, E: Send>(
    items: Vec<I>,
    n: usize,
    f: impl Fn(I) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let n = n.min(items.len()).max(1);
    if n == 1 {
        return items.into_iter().try_for_each(f);
    }
    let run = items.len().div_ceil(n);
    let mut runs: Vec<Vec<I>> = Vec::with_capacity(n);
    let mut it = items.into_iter().peekable();
    while it.peek().is_some() {
        runs.push(it.by_ref().take(run).collect());
    }
    let f = &f;
    let results: Vec<Result<(), E>> = thread::scope(|s| {
        let hs: Vec<_> = runs
            .into_iter()
            .map(|r| s.spawn(move || r.into_iter().try_for_each(f)))
            .collect();
        hs.into_iter().map(|h| joined(h.join())).collect()
    });
    results.into_iter().collect()
}

/// `f(item, slab)` where `slab` is the item's `slab`-long window of `out`; `slab == 0` passes `&mut []`.
pub fn try_for_each_slab<T: Send, I: Sync, E: Send + From<BadThreads>>(
    out: &mut [T],
    slab: usize,
    items: &[I],
    f: impl Fn(&I, &mut [T]) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let n = threads()?.min(items.len()).max(1);
    let run = items.len().div_ceil(n).max(1);
    let work = |is: &[I], dst: &mut [T]| -> Result<(), E> {
        for (k, it) in is.iter().enumerate() {
            f(
                it,
                if slab == 0 {
                    &mut []
                } else {
                    &mut dst[k * slab..(k + 1) * slab]
                },
            )?;
        }
        Ok(())
    };
    if n == 1 {
        return work(items, out);
    }
    let mut results: Vec<Result<(), E>> = Vec::new();
    thread::scope(|s| {
        let mut rest = out;
        let hs: Vec<_> = items
            .chunks(run)
            .map(|c| {
                let take = if slab == 0 { 0 } else { c.len() * slab };
                let (dst, tail) = std::mem::take(&mut rest).split_at_mut(take);
                rest = tail;
                s.spawn(|| work(c, dst))
            })
            .collect();
        results.extend(hs.into_iter().map(|h| joined(h.join())));
    });
    results.into_iter().collect()
}

/// `f(first, run)` over `out` cut into at most `threads` contiguous runs of whole `unit`-long
/// pieces (`first` = index of the run's first piece), for a kernel that wants one scratch per
/// thread. The cut depends on `threads` but each piece's work must not; the first error in run
/// order wins. A trailing partial piece goes to the last run; `unit == 0` is one run.
pub fn try_for_each_run<T: Send, E: Send>(
    out: &mut [T],
    unit: usize,
    threads: usize,
    f: impl Fn(usize, &mut [T]) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let pieces = out.len().checked_div(unit).unwrap_or(1);
    let n = threads.min(pieces).max(1);
    if n == 1 {
        return f(0, out);
    }
    let run = pieces.div_ceil(n);
    thread::scope(|s| {
        let hs: Vec<_> = out
            .chunks_mut(run * unit)
            .enumerate()
            .map(|(k, c)| {
                let f = &f;
                s.spawn(move || f(k * run, c))
            })
            .collect();
        let results: Vec<Result<(), E>> = hs.into_iter().map(|h| joined(h.join())).collect();
        results.into_iter().collect()
    })
}

#[cfg(test)]
#[path = "scoped_par_tests.rs"]
mod tests;
