//! The reader cache's item tier and loader schedules, from the reader's side: configure the item
//! budget and the eviction policy, register the order a loader pass reads an index in, advance its
//! cursor, and serve an item through the cache. State lives in `read_cache`'s one store, under its
//! one lock and fork reset; this file adds no cache of its own.
//!
//! - `item` serves a deterministic item build: a hit is a clone of the cached value (never a view,
//!   so the caller owns what it gets); a miss builds outside the lock and keeps a clone only when
//!   the policy admits it. Served values are the build's whatever the budget, policy, schedule or
//!   thread count; those decide only residency.
//! - While a build runs, the blocks it reads are recorded as read by that item, so the block tier's
//!   Belady eviction sees each block's next use through the items that read it.
//! - An item naming a file changed within the racy window (`read_cache::is_racy`) is not kept: its
//!   identity cannot tell a same-tick rewrite apart, and an item has no source bytes to re-check.
//! - Peak memory per process: the item budget plus, per reading thread, one item being built and,
//!   on a hit, its clone.

use super::error::{Error, Result};
use super::read_cache::with;
use super::read_cache_items::{Files, Found, ItemStats, Value};
use super::read_cache_plan::{IndexId, ItemRef, Policy};
use super::read_cache_racy::is_racy;
use super::read_cache_store::FileId;
use std::cell::Cell;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, AtomicU64, Ordering};

const UNSET: u64 = u64::MAX;
static ITEM_BUDGET: AtomicU64 = AtomicU64::new(UNSET);
/// 0: unset (Belady), 1: Belady, 2: LRU.
static POLICY: AtomicU8 = AtomicU8::new(0);

/// Bytes an item entry is charged beyond its arrays: its stamps, names and bookkeeping.
pub const ENTRY_OVERHEAD: u64 = 4096;

thread_local! {
    static READING: Cell<Option<ItemRef>> = const { Cell::new(None) };
}

fn code(p: Policy) -> u8 {
    match p {
        Policy::Belady => 1,
        Policy::Lru => 2,
    }
}

/// Set this process's item budget in bytes (0 = off) and the item tier's eviction policy. The
/// first call wins; a different value later raises, as `read_cache::configure` does.
pub fn configure_items(budget_bytes: u64, item_policy: &str) -> Result<()> {
    let p = code(Policy::parse(item_policy)?);
    if budget_bytes == UNSET {
        return Err(Error::Value("item cache budget is out of range".into()));
    }
    let pid = std::process::id();
    let cur =
        match ITEM_BUDGET.compare_exchange(UNSET, budget_bytes, Ordering::SeqCst, Ordering::SeqCst)
        {
            Ok(_) => budget_bytes,
            Err(cur) => cur,
        };
    if cur != budget_bytes {
        return Err(Error::Value(format!(
            "item cache of pid {pid} is already configured with {cur} bytes; it cannot change to \
             {budget_bytes} within a process"
        )));
    }
    match POLICY.compare_exchange(0, p, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(()),
        Err(cur) if cur == p => Ok(()),
        Err(_) => Err(Error::Value(format!(
            "item cache policy of pid {pid} is already {:?}; it cannot change to {item_policy:?} \
             within a process",
            item_policy_name()
        ))),
    }
}

pub fn item_budget() -> u64 {
    match ITEM_BUDGET.load(Ordering::Relaxed) {
        UNSET => 0,
        b => b,
    }
}

/// The item tier's eviction policy; the block tier is always least recently used.
pub fn item_policy() -> Policy {
    match POLICY.load(Ordering::Relaxed) {
        2 => Policy::Lru,
        _ => Policy::Belady,
    }
}

pub fn item_policy_name() -> &'static str {
    item_policy().name()
}

/// The item whose build is running on this thread, if any.
pub fn current() -> Option<ItemRef> {
    READING.with(Cell::get)
}

/// `f` with item `r` recorded as this thread's reader.
pub fn reading<R>(r: ItemRef, f: impl FnOnce() -> R) -> R {
    let before = READING.with(|c| c.replace(Some(r)));
    let out = f();
    READING.with(|c| c.set(before));
    out
}

/// Index `id` is read next in order `seq` (one pass, then the next when known).
pub fn schedule(id: IndexId, seq: &[u32]) {
    with(|i| i.plan.schedule(id, seq));
}

/// Every item of `id`'s schedule before `pos` has been handed to a reader.
pub fn advance(id: IndexId, pos: u32) {
    with(|i| i.plan.advance(id, pos));
}

pub(super) fn identities(paths: &[String]) -> Files {
    Arc::new(
        paths
            .iter()
            .map(|p| (PathBuf::from(p), FileId::stat(p.as_ref()).ok()))
            .collect(),
    )
}

pub(super) fn unchanged(files: &Files) -> bool {
    files.iter().all(|(p, id)| FileId::stat(p).ok() == *id)
}

fn cloned<T: Clone + 'static>(v: &Value) -> Option<T> {
    v.downcast_ref::<T>().cloned()
}

/// Item `r`, naming the files `paths`: cached, or `build` run (outside the lock) and kept within
/// the item budget when the policy admits it. `bytes` is what a kept value is charged besides
/// `ENTRY_OVERHEAD`.
pub fn item<T: Clone + Send + Sync + 'static>(
    r: ItemRef,
    paths: &[String],
    bytes: impl Fn(&T) -> u64,
    build: impl FnOnce() -> Result<T>,
) -> Result<T> {
    let budget = item_budget();
    if budget == 0 {
        return reading(r, build);
    }
    let found = with(|i| {
        if !i.plan.scheduled(r.0) {
            i.items.stats.unscheduled += 1;
        }
        let t = i.next();
        i.items.get(r, t, i.plan.generation)
    });
    let hit = match found {
        Found::Hit(v) => Some(v),
        Found::Check(v, files) if unchanged(&files) => {
            with(|i| i.items.confirm(r, i.plan.generation));
            Some(v)
        }
        Found::Check(..) => {
            with(|i| {
                i.items.remove(r);
                i.items.stats.stale += 1;
            });
            None
        }
        Found::Miss => None,
    };
    if let Some(out) = hit.as_ref().and_then(cloned::<T>) {
        with(|i| i.items.stats.hits += 1);
        return Ok(out);
    }
    // Identities before the build: a file rewritten while it is read shows as changed later.
    let files = identities(paths);
    // A file changed too recently for its identity to be exact: the item is served, never kept.
    let fresh = files.iter().any(|(_, id)| id.as_ref().is_some_and(is_racy));
    let v = reading(r, build)?;
    let n = bytes(&v) + ENTRY_OVERHEAD;
    let admit = with(|i| {
        i.items.stats.misses += 1;
        if fresh {
            i.items.stats.racy += 1;
            return false;
        }
        let t = i.tick();
        i.items.admits(r, n, t, budget, item_policy(), &i.plan)
    });
    if admit {
        let kept: Value = Arc::new(v.clone());
        with(|i| {
            let at = (i.next(), i.plan.generation);
            i.items
                .insert(r, kept, n, files, at, budget, item_policy(), &i.plan);
        });
    }
    Ok(v)
}

/// The item tier's counters, resident bytes and budget.
/// Whether item `r` is held, without counting a lookup.
pub fn resident(r: ItemRef) -> bool {
    with(|i| i.items.contains(r))
}

pub fn item_stats() -> (ItemStats, u64, u64) {
    with(|i| (i.items.stats, i.items.bytes, item_budget()))
}
