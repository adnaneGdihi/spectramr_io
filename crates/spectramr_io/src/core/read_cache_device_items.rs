//! The reader cache's device item tier, as bookkeeping: which items a consumer holds on the
//! accelerator, their bytes, how many batches in flight still need each one (`pins`), and the
//! skeleton (an item whose arrays are zeros) a hole is served from. The device bytes themselves
//! live in the consumer's allocator (`spectramr_io.device_items`); this store only decides. No
//! locking here; `read_cache` owns the one lock and fork.
//!
//! - A pinned entry is never evicted: a batch was built with a hole for it and has not been
//!   filled yet. Eviction ranks only unpinned entries, so a full set of pinned entries declines.
//! - Every entry that leaves (evicted, stale) is queued in `gone` for the consumer to free.
//! - A pending skeleton is the one built at a miss, waiting for the consumer to admit or decline
//!   the item once it has the item's device bytes; at most `PENDING_CAP` wait.

use super::read_cache_items::{Files, Value};
use super::read_cache_plan::{ItemRef, Plan, Policy, belady_victims, rank};
use std::collections::{BTreeMap, HashMap};

/// Pending skeletons kept at most; a consumer that drops batches unfilled cannot grow this.
pub const PENDING_CAP: usize = 4096;

struct Held {
    skeleton: Value,
    files: Files,
    bytes: u64,
    pins: u32,
    tick: u64,
    /// The plan generation the files were last confirmed in.
    checked: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DeviceStats {
    /// Items served as holes (their device copy fills the batch).
    pub holes: u64,
    pub admitted: u64,
    /// Items the policy, the budget or the pins turned away.
    pub declined: u64,
    pub evictions: u64,
    /// Entries dropped because a file they name changed.
    pub stale: u64,
    /// Items not admitted because a file they name changed within the racy window.
    pub racy: u64,
}

#[derive(Default)]
pub struct DeviceItems {
    map: HashMap<ItemRef, Held>,
    /// LRU order: tick of last use -> item.
    order: BTreeMap<u64, ItemRef>,
    pending: HashMap<ItemRef, (Value, Files)>,
    gone: Vec<ItemRef>,
    pub bytes: u64,
    pub stats: DeviceStats,
}

/// What `take` found.
pub enum Taken {
    Miss,
    /// Pinned and confirmed in this generation.
    Hole(Value),
    /// Resident and unpinned; its files must be re-checked first.
    Check(Files),
}

impl DeviceItems {
    pub fn contains(&self, r: ItemRef) -> bool {
        self.map.contains_key(&r)
    }

    pub fn pinned(&self) -> u64 {
        self.map.values().map(|h| u64::from(h.pins)).sum()
    }

    /// Pin item `r` for a hole when it is resident and confirmed in `generation`.
    pub fn take(&mut self, r: ItemRef, tick: u64, generation: u64) -> Taken {
        let Some(h) = self.map.get_mut(&r) else {
            return Taken::Miss;
        };
        if h.checked != generation {
            return Taken::Check(h.files.clone());
        }
        h.pins += 1;
        self.order.remove(&h.tick);
        h.tick = tick;
        self.order.insert(tick, r);
        self.stats.holes += 1;
        Taken::Hole(h.skeleton.clone())
    }

    pub fn confirm(&mut self, r: ItemRef, generation: u64) {
        if let Some(h) = self.map.get_mut(&r) {
            h.checked = generation;
        }
    }

    /// Drop `r` because a file it names changed; it is unpinned (a pinned entry is confirmed).
    pub fn stale(&mut self, r: ItemRef) {
        if self.map.get(&r).is_some_and(|h| h.pins == 0) {
            self.remove(r);
            self.stats.stale += 1;
        }
    }

    pub fn release(&mut self, r: ItemRef) {
        if let Some(h) = self.map.get_mut(&r) {
            h.pins = h.pins.saturating_sub(1);
        }
    }

    /// Keep the skeleton of a missed item until the consumer admits or declines it.
    pub fn offer(&mut self, r: ItemRef, skeleton: Value, files: Files) {
        if self.map.contains_key(&r) {
            return;
        }
        if self.pending.len() >= PENDING_CAP && !self.pending.contains_key(&r) {
            self.pending.clear();
        }
        self.pending.insert(r, (skeleton, files));
    }

    /// Admit item `r` of `bytes` within `budget` under `policy`, evicting unpinned entries; false
    /// when it has no pending skeleton, does not fit, or (Belady) every candidate is read sooner.
    #[allow(clippy::too_many_arguments)]
    pub fn admit(
        &mut self,
        r: ItemRef,
        bytes: u64,
        (tick, generation): (u64, u64),
        budget: u64,
        policy: Policy,
        plan: &Plan,
        racy: impl Fn(&Files) -> bool,
    ) -> bool {
        let Some((skeleton, files)) = self.pending.remove(&r) else {
            return false;
        };
        if self.map.contains_key(&r) {
            return false;
        }
        if racy(&files) {
            self.stats.racy += 1;
            return false;
        }
        let need = (self.bytes + bytes).saturating_sub(budget);
        let doomed = if bytes > budget {
            None
        } else if need == 0 {
            Some(Vec::new())
        } else {
            self.victims(need, rank(plan.next_item(r), tick), policy, plan)
        };
        let Some(doomed) = doomed else {
            self.stats.declined += 1;
            return false;
        };
        for k in doomed {
            self.remove(k);
            self.stats.evictions += 1;
        }
        let h = Held {
            skeleton,
            files,
            bytes,
            pins: 0,
            tick,
            checked: generation,
        };
        self.map.insert(r, h);
        self.order.insert(tick, r);
        self.bytes += bytes;
        self.stats.admitted += 1;
        true
    }

    /// Unpinned entries to evict for `need` bytes; `None` when they do not free enough or
    /// (Belady) the incoming item is read later than every candidate of the first window.
    fn victims(
        &self,
        need: u64,
        incoming: (u64, u64),
        policy: Policy,
        plan: &Plan,
    ) -> Option<Vec<ItemRef>> {
        let free = self.order.iter().filter(|(_, r)| self.map[*r].pins == 0);
        let size = |r: &ItemRef| self.map.get(r).map_or(0, |h| h.bytes);
        let doomed = match policy {
            Policy::Belady => belady_victims(
                free.map(|(t, r)| (*t, r)),
                |r| plan.next_item(*r),
                size,
                need,
                incoming,
            )?,
            Policy::Lru => {
                let mut freed = 0;
                free.map(|(_, r)| *r)
                    .take_while(|r| {
                        let more = freed < need;
                        freed += size(r);
                        more
                    })
                    .collect()
            }
        };
        (doomed.iter().map(size).sum::<u64>() >= need).then_some(doomed)
    }

    fn remove(&mut self, r: ItemRef) {
        if let Some(h) = self.map.remove(&r) {
            self.order.remove(&h.tick);
            self.bytes -= h.bytes;
            self.gone.push(r);
        }
    }

    /// The entries that left since the last call, for the consumer to free.
    pub fn drain(&mut self) -> Vec<ItemRef> {
        std::mem::take(&mut self.gone)
    }
}
