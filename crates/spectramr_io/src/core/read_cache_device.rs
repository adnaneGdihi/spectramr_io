//! The device item tier, from the reader's side: configure its budget, serve a hole for an item
//! the consumer holds on the accelerator, offer a missed item's skeleton, and let the consumer
//! admit, release and free entries. State lives in `read_cache`'s one store, under its one lock
//! and fork reset (`read_cache_device_items`); the eviction policy is the item tier's.
//!
//! A hole is served only where the caller opened a hole scope (`with_holes`, the item path of a
//! loader pass that a device consumer created, `set_consumer`); everywhere else an item is whole. The scope
//! records what each item read did (`Outcome`), so the loader can check that the dataset handed
//! back the very object that was built before it lists the item in the batch's manifest.

use super::error::{Error, Result};
use super::read_cache::with;
use super::read_cache_device_items::{DeviceStats, Taken};
use super::read_cache_items::{Files, Value};
use super::read_cache_plan::ItemRef;
use super::read_cache_racy::is_racy;
use super::read_cache_tier::{identities, item_policy, unchanged};
use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicU64, Ordering};

const UNSET: u64 = u64::MAX;
static BUDGET: AtomicU64 = AtomicU64::new(UNSET);

/// What the item read inside a hole scope did: item `r` was served as a hole (`hole`), or built
/// whole with its skeleton offered; `object` is the address of the Python object handed back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub r: ItemRef,
    pub hole: bool,
    pub object: usize,
}

thread_local! {
    static SCOPE: RefCell<Option<Option<Outcome>>> = const { RefCell::new(None) };
    static CONSUMER: Cell<bool> = const { Cell::new(false) };
}

/// Mark this thread as a device consumer creating a loader pass; the previous mark.
pub fn set_consumer(on: bool) -> bool {
    CONSUMER.with(|c| c.replace(on))
}

/// Whether a loader pass created on this thread now is consumed by `to_device`.
pub fn consumer() -> bool {
    CONSUMER.with(Cell::get)
}

/// Set this process's device item budget in bytes (0 = off), once: a different value later raises.
pub fn configure(budget_bytes: u64) -> Result<()> {
    if budget_bytes == UNSET {
        return Err(Error::Value("device item budget is out of range".into()));
    }
    match BUDGET.compare_exchange(UNSET, budget_bytes, Ordering::SeqCst, Ordering::SeqCst) {
        Ok(_) => Ok(()),
        Err(cur) if cur == budget_bytes => Ok(()),
        Err(cur) => Err(Error::Value(format!(
            "device item budget of pid {} is already configured with {cur} bytes; it cannot \
             change to {budget_bytes} within a process",
            std::process::id()
        ))),
    }
}

pub fn budget() -> u64 {
    match BUDGET.load(Ordering::Relaxed) {
        UNSET => 0,
        b => b,
    }
}

/// `f` inside a hole scope; what its one item read did, if it read through the tier.
pub fn with_holes<R>(f: impl FnOnce() -> R) -> (R, Option<Outcome>) {
    let before = SCOPE.with(|s| s.replace(Some(None)));
    let out = f();
    let seen = SCOPE.with(|s| s.replace(before)).flatten();
    (out, seen)
}

/// Whether this thread is inside a hole scope and the tier is on.
pub fn holes_open() -> bool {
    budget() > 0 && SCOPE.with(|s| s.borrow().is_some())
}

/// Record what this thread's item read did, for the enclosing hole scope.
pub fn record(o: Outcome) {
    SCOPE.with(|s| {
        if let Some(slot) = s.borrow_mut().as_mut() {
            *slot = Some(o);
        }
    });
}

/// The skeleton of item `r`, pinned for one hole, when the consumer holds it; files re-checked
/// once per plan generation, and a changed entry dropped (`stale`).
pub fn take(r: ItemRef) -> Option<Value> {
    let found = with(|i| {
        let t = i.next();
        i.device.take(r, t, i.plan.generation)
    });
    match found {
        Taken::Hole(v) => Some(v),
        Taken::Miss => None,
        Taken::Check(files) if unchanged(&files) => {
            with(|i| i.device.confirm(r, i.plan.generation));
            take(r)
        }
        Taken::Check(_) => {
            with(|i| i.device.stale(r));
            None
        }
    }
}

/// The identities of the files an item names, taken before its build: a file rewritten while it
/// is read then shows as changed at the next re-stat.
pub struct Identities(Files);

pub fn identify(paths: &[String]) -> Identities {
    Identities(identities(paths))
}

/// Keep the skeleton of missed item `r` for `admit`.
pub fn offer<T: Send + Sync + 'static>(r: ItemRef, skeleton: T, files: Identities) {
    let v: Value = std::sync::Arc::new(skeleton);
    with(|i| i.device.offer(r, v, files.0));
}

/// Admit item `r` of `bytes` device bytes; false: the consumer must not keep it.
pub fn admit(r: ItemRef, bytes: u64) -> bool {
    let budget = budget();
    if budget == 0 {
        return false;
    }
    let racy = |f: &Files| f.iter().any(|(_, id)| id.as_ref().is_some_and(is_racy));
    with(|i| {
        let at = (i.next(), i.plan.generation);
        let policy = item_policy();
        i.device.admit(r, bytes, at, budget, policy, &i.plan, racy)
    })
}

/// One hole of item `r` was filled.
pub fn release(r: ItemRef) {
    with(|i| i.device.release(r));
}

/// The entries that left since the last call (the consumer frees their device bytes).
pub fn drain() -> Vec<ItemRef> {
    with(|i| i.device.drain())
}

/// Counters, resident bytes and pins in flight.
pub fn stats() -> (DeviceStats, u64, u64) {
    with(|i| (i.device.stats, i.device.bytes, i.device.pinned()))
}

/// Whether item `r` is held on the device, without counting a lookup.
pub fn resident(r: ItemRef) -> bool {
    with(|i| i.device.contains(r))
}
