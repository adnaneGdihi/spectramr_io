//! The reader cache's knowledge of the future: per dataset index, the item order the running loader
//! pass will read (this pass, then the next when it is known) and a cursor at the batch being
//! served; and, per cached block, the items that read it. From those, the next use of an item or a
//! block, which Belady eviction compares. No locking here; `read_cache` owns the one lock.
//!
//! The plan decides only which entries stay resident, never a value: a wrong or missing schedule
//! costs hits, nothing else. An entry with no known next use is the furthest of all; ties (all
//! unknown, the state with no schedule) fall back to least recently used, so `belady` without a
//! schedule evicts exactly as `lru` does.

use super::error::{Error, Result};
use std::collections::HashMap;

/// A dataset index, by the leading 128 bits of its blake2b-256 digest.
pub type IndexId = u128;

/// One item of one index.
pub type ItemRef = (IndexId, u32);

/// How a full tier picks what to drop.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    /// The entry whose next use is furthest (unknown = furthest), least recent among ties; an
    /// incoming entry used later than every resident one is not kept.
    Belady,
    /// The least recently used entry.
    Lru,
}

impl Policy {
    pub fn parse(name: &str) -> Result<Policy> {
        match name {
            "belady" => Ok(Policy::Belady),
            "lru" => Ok(Policy::Lru),
            other => Err(Error::Value(format!(
                "reader cache policy {other:?} is not one of 'belady', 'lru'"
            ))),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Policy::Belady => "belady",
            Policy::Lru => "lru",
        }
    }
}

/// The order one index's items are read in: `seq[p]` is read at position `p`.
struct Schedule {
    /// Item -> its positions, ascending.
    at: HashMap<u32, Vec<u32>>,
    cursor: u32,
}

impl Schedule {
    fn new(seq: &[u32]) -> Schedule {
        let mut at: HashMap<u32, Vec<u32>> = HashMap::new();
        for (p, &i) in seq.iter().enumerate() {
            at.entry(i).or_default().push(p as u32);
        }
        Schedule { at, cursor: 0 }
    }

    /// The position of item `i`'s next read at or after the cursor; `None`: not read again.
    fn next_at(&self, i: u32) -> Option<u32> {
        let ps = self.at.get(&i)?;
        ps.get(ps.partition_point(|&p| p < self.cursor)).copied()
    }

    /// Positions from the cursor to item `i`'s next read; `None` when it is not read again.
    fn next(&self, i: u32) -> Option<u64> {
        self.next_at(i).map(|p| u64::from(p - self.cursor))
    }
}

/// Every index's schedule and every block's readers.
#[derive(Default)]
pub struct Plan {
    schedules: HashMap<IndexId, Schedule>,
    /// Bumped by every schedule: an item entry checked in this generation is not re-checked.
    pub generation: u64,
}

impl Plan {
    /// Index `id` is about to be read in order `seq` (a pass, and the next one when known); the
    /// previous schedule of `id` is replaced and the cursor starts at 0.
    pub fn schedule(&mut self, id: IndexId, seq: &[u32]) {
        self.schedules.insert(id, Schedule::new(seq));
        self.generation += 1;
    }

    /// The batch starting at `pos` of `id`'s schedule is being served; the cursor never goes back.
    pub fn advance(&mut self, id: IndexId, pos: u32) {
        if let Some(s) = self.schedules.get_mut(&id) {
            s.cursor = s.cursor.max(pos);
        }
    }

    pub fn scheduled(&self, id: IndexId) -> bool {
        self.schedules.contains_key(&id)
    }

    /// Positions until item `r` is read again; `None`: unknown or never.
    pub fn next_item(&self, r: ItemRef) -> Option<u64> {
        self.schedules.get(&r.0)?.next(r.1)
    }

    /// Index `id`'s cursor, when it has a schedule.
    pub fn cursor(&self, id: IndexId) -> Option<u32> {
        self.schedules.get(&id).map(|s| s.cursor)
    }

    /// The earliest position at or after the cursor where any of `users`, all items of index `id`,
    /// is read; `None`: never in this schedule. It stays exact until the cursor passes it.
    pub fn next_at_of(&self, id: IndexId, users: &[ItemRef]) -> Option<u32> {
        let s = self.schedules.get(&id)?;
        users.iter().filter_map(|r| s.next_at(r.1)).min()
    }

    /// Positions until any of `users` is read again; `None`: unknown or never.
    pub fn next_of(&self, users: &[ItemRef]) -> Option<u64> {
        users.iter().filter_map(|&r| self.next_item(r)).min()
    }
}

/// The Belady rank of an entry: larger is evicted first. Unknown next use ranks above every known
/// one; among equal next uses the older tick ranks higher.
pub fn rank(next: Option<u64>, tick: u64) -> (u64, u64) {
    (next.unwrap_or(u64::MAX), u64::MAX - tick)
}

/// How many of the least recently used entries a Belady eviction ranks at a time. Ranking every
/// resident per insert cost 12x the decode with ~1e5 small chunks resident (m4raw, 512 MiB).
pub const BELADY_WINDOW: usize = 64;

/// The entries Belady evicts to free `need` bytes for an entry ranked `incoming`: walk `lru`
/// (least recent first, as `(tick, key)`) a window at a time and take each window's worst first.
/// `None`: the incoming entry is read later than the worst entry of the first window, so it is
/// not kept. Without a schedule every rank ties on next use and this is exactly LRU.
pub fn belady_victims<'a, K: Clone + 'a>(
    mut lru: impl Iterator<Item = (u64, &'a K)>,
    next: impl Fn(&K) -> Option<u64>,
    size: impl Fn(&K) -> u64,
    need: u64,
    incoming: (u64, u64),
) -> Option<Vec<K>> {
    let (mut doomed, mut freed) = (Vec::new(), 0u64);
    while freed < need {
        let mut window: Vec<((u64, u64), &K)> = lru
            .by_ref()
            .take(BELADY_WINDOW)
            .map(|(at, k)| (rank(next(k), at), k))
            .collect();
        if window.is_empty() {
            break;
        }
        window.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
        if doomed.is_empty() && window[0].0 <= incoming {
            return None;
        }
        for (_, k) in window {
            if freed >= need {
                break;
            }
            freed += size(k);
            doomed.push(k.clone());
        }
    }
    Some(doomed)
}
