//! Fork-safe data parallelism for the readers and kernels.
//!
//! A forked DataLoader worker inherits a rayon pool whose threads did not survive the fork, so
//! `par_iter` hangs in the child. Parallel calls here run on a team of parked threads keyed by
//! process id (`scoped_par_team.rs`): a forked child builds its own team and never waits on the
//! parent's. Workers set `RAYON_NUM_THREADS=1`, which this honours, so they run inline.
//! Every parallel kernel of the library runs here; none uses the global rayon pool.
//! The one long-lived exception is [`Ordered`] (`scoped_par_pool.rs`): the loader's worker
//! threads, which live for one pass and run every kernel they call inline.

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::thread;

/// The count `set_threads` chose (0: `RAYON_NUM_THREADS`, else all cores), and whether a
/// parallel call has run, after which the count is fixed for the process.
static CHOSEN: AtomicUsize = AtomicUsize::new(0);
static FIXED: AtomicBool = AtomicBool::new(false);
/// In a forked child, the count its parent chose: it yields to the child's `RAYON_NUM_THREADS`.
static INHERITED: AtomicUsize = AtomicUsize::new(0);

/// After `fork`, in the child (from `read_cache`'s handler): the count is open again.
pub(super) fn fork_child() {
    let n = CHOSEN.swap(0, Ordering::SeqCst);
    if n != 0 {
        INHERITED.store(n, Ordering::SeqCst);
    }
    FIXED.store(false, Ordering::SeqCst);
}

/// Fix the thread count of every later call (0: `RAYON_NUM_THREADS`, else all cores). Only
/// before the first parallel call, and only once: a later call raises instead of resizing.
pub fn set_threads(n: usize) -> Result<(), String> {
    if !super::read_cache::hook_fork() {
        return Err("the fork handlers could not be registered".into());
    }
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

/// Whether this thread is a loader pass's worker.
pub fn in_pool() -> bool {
    IN_POOL.with(Cell::get)
}

#[path = "scoped_par_pool.rs"]
mod pool;
pub use pool::{Ordered, Panicked, Stalled};

#[path = "scoped_par_team.rs"]
mod team;

/// `f(i, item)` for every item, each on its own team index (item 0 on the caller), results in
/// item order: the one way the calls below go parallel.
fn par_each<C: Send, O: Send>(items: Vec<C>, f: impl Fn(usize, C) -> O + Sync) -> Vec<O> {
    let inputs: Vec<Mutex<Option<C>>> = items.into_iter().map(|c| Mutex::new(Some(c))).collect();
    let outputs: Vec<Mutex<Option<O>>> = inputs.iter().map(|_| Mutex::new(None)).collect();
    let take = |m: &Mutex<Option<C>>| m.lock().unwrap_or_else(PoisonError::into_inner).take();
    team::run(inputs.len(), &|i| {
        let c = take(&inputs[i]).expect("each index runs once");
        let o = f(i, c);
        *outputs[i].lock().unwrap_or_else(PoisonError::into_inner) = Some(o);
    });
    outputs
        .into_iter()
        .map(|m| {
            m.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .expect("every index ran")
        })
        .collect()
}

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
/// else (in a forked child) the parent's count, else the logical cores. The first call fixes it.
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
    let chosen = CHOSEN.load(Ordering::SeqCst);
    if chosen != 0 {
        return Ok(chosen);
    }
    Ok(
        env_threads()?.unwrap_or_else(|| match INHERITED.load(Ordering::SeqCst) {
            0 => cores(),
            n => n,
        }),
    )
}

/// Logical cores, read once: `available_parallelism` re-reads the cgroup files on every call
/// (about 20 us), which is several times a small kernel call.
fn cores() -> usize {
    static CORES: OnceLock<usize> = OnceLock::new();
    *CORES.get_or_init(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Below this many bytes of work a call runs inline; threads cost ~20 us to start.
pub const PAR_MIN_BYTES: usize = 1 << 20;

/// The threads a call touching `bytes` of memory should use: 1 below [`PAR_MIN_BYTES`], else
/// `threads`, at least 1 and at most the machine's cores.
pub fn threads_for(bytes: usize, threads: usize) -> usize {
    if bytes < PAR_MIN_BYTES {
        1
    } else {
        threads.clamp(1, cores())
    }
}

/// [`threads_for`] the pinned count, leaving it unfixed when `bytes` is too small to split.
pub fn threads_for_bytes(bytes: usize) -> Result<usize, BadThreads> {
    if bytes < PAR_MIN_BYTES {
        return Ok(1);
    }
    Ok(threads_for(bytes, threads()?))
}

/// `f` over `x` cut into at most `n` contiguous runs, results in run order.
pub fn map_runs<I: Sync, O: Send>(x: &[I], n: usize, f: impl Fn(&[I]) -> O + Sync) -> Vec<O> {
    let n = n.min(x.len()).max(1);
    if n == 1 {
        return vec![f(x)];
    }
    par_each(x.chunks(x.len().div_ceil(n)).collect(), |_, c| f(c))
}

/// [`try_for_each_run`] for a body that cannot fail.
pub fn for_each_run<T: Send>(
    out: &mut [T],
    unit: usize,
    threads: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) {
    let done: Result<(), std::convert::Infallible> =
        try_for_each_run(out, unit, threads, |first, run| {
            f(first, run);
            Ok(())
        });
    match done {
        Ok(()) => {}
    }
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
    let parts: Vec<Result<Vec<O>, E>> = par_each(items.chunks(run).collect(), |_, c| {
        c.iter().map(&f).collect::<Result<Vec<O>, E>>()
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
    let results: Vec<Result<(), E>> = par_each(runs, |_, r| r.into_iter().try_for_each(&f));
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
    let mut rest = out;
    let jobs: Vec<(&[I], &mut [T])> = items
        .chunks(run)
        .map(|c| {
            let take = if slab == 0 { 0 } else { c.len() * slab };
            let (dst, tail) = std::mem::take(&mut rest).split_at_mut(take);
            rest = tail;
            (c, dst)
        })
        .collect();
    par_each(jobs, |_, (c, dst)| work(c, dst))
        .into_iter()
        .collect()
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
    par_each(out.chunks_mut(run * unit).collect(), |k, c| f(k * run, c))
        .into_iter()
        .collect()
}

#[cfg(test)]
#[path = "scoped_par_tests.rs"]
pub(crate) mod tests;
