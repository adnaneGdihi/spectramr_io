//! The reader cache's item tier: whole dataset items (the output of a deterministic item build),
//! keyed by `(index, item)`, under their own byte budget beside the block tier and evicted by the
//! same policy. The value is opaque here (`Arc<dyn Any>`); the binding that built it clones it out.
//! No locking here; `read_cache` owns the one lock and fork.
//!
//! An entry carries the identity of every file its item names. A hit re-stats those files once
//! per schedule generation (once per loader pass), not per hit: a file rewritten during a pass
//! is seen at the next pass, where the entry is dropped and the item rebuilt (`stale`).

use super::read_cache_plan::{ItemRef, Plan, Policy, rank};
use super::read_cache_store::FileId;
use std::any::Any;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

pub type Value = Arc<dyn Any + Send + Sync>;

/// The files an item names and what each was when the item was built (`None`: no file there).
pub type Files = Arc<Vec<(PathBuf, Option<FileId>)>>;

struct Entry {
    value: Value,
    bytes: u64,
    files: Files,
    tick: u64,
    /// The plan generation the files were last confirmed in.
    checked: u64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ItemStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    /// Items not kept because each resident one is read sooner (Belady).
    pub bypassed: u64,
    pub oversize: u64,
    /// Entries dropped because a file they name changed.
    pub stale: u64,
    /// Items built from a file changed within the racy window, served and not kept.
    pub racy: u64,
    /// Lookups of an item whose index has no schedule.
    pub unscheduled: u64,
}

#[derive(Default)]
pub struct Items {
    map: HashMap<ItemRef, Entry>,
    pub bytes: u64,
    pub stats: ItemStats,
}

/// What a lookup found.
pub enum Found {
    Miss,
    /// Confirmed in this generation.
    Hit(Value),
    /// Resident, but its files must be re-checked before it is served.
    Check(Value, Files),
}

impl Items {
    pub fn get(&mut self, r: ItemRef, tick: u64, generation: u64) -> Found {
        let Some(e) = self.map.get_mut(&r) else {
            return Found::Miss;
        };
        e.tick = tick;
        if e.checked == generation {
            Found::Hit(e.value.clone())
        } else {
            Found::Check(e.value.clone(), e.files.clone())
        }
    }

    /// The files of `r` were confirmed unchanged in `generation`.
    pub fn confirm(&mut self, r: ItemRef, generation: u64) {
        if let Some(e) = self.map.get_mut(&r) {
            e.checked = generation;
        }
    }

    pub fn remove(&mut self, r: ItemRef) {
        if let Some(e) = self.map.remove(&r) {
            self.bytes -= e.bytes;
        }
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    #[cfg(test)]
    pub fn contains(&self, r: ItemRef) -> bool {
        self.map.contains_key(&r)
    }

    /// Whether `insert` would keep item `r` of `bytes`: it fits the budget, and under Belady some
    /// resident item that would have to go is read later than it. Counts what it turns away.
    pub fn admits(
        &mut self,
        r: ItemRef,
        bytes: u64,
        tick: u64,
        budget: u64,
        policy: Policy,
        plan: &Plan,
    ) -> bool {
        if self.map.contains_key(&r) {
            return false;
        }
        if bytes > budget {
            self.stats.oversize += 1;
            return false;
        }
        if policy == Policy::Lru || self.bytes + bytes <= budget {
            return true;
        }
        let mine = rank(plan.next_item(r), tick);
        let worst = self
            .map
            .iter()
            .map(|(&k, e)| rank(plan.next_item(k), e.tick))
            .max();
        let keep = !worst.is_some_and(|w| w <= mine);
        if !keep {
            self.stats.bypassed += 1;
        }
        keep
    }

    /// Keep `value` (of `bytes`) as item `r` within `budget`, dropping what `policy` picks; the
    /// caller asked `admits` first.
    #[allow(clippy::too_many_arguments)]
    pub fn insert(
        &mut self,
        r: ItemRef,
        value: Value,
        bytes: u64,
        files: Files,
        (tick, generation): (u64, u64),
        budget: u64,
        policy: Policy,
        plan: &Plan,
    ) {
        if self.map.contains_key(&r) {
            return;
        }
        if bytes > budget {
            return;
        }
        let mut doomed: Vec<((u64, u64), ItemRef)> = Vec::new();
        if self.bytes + bytes > budget {
            doomed = self
                .map
                .iter()
                .map(|(&k, e)| match policy {
                    Policy::Belady => (rank(plan.next_item(k), e.tick), k),
                    Policy::Lru => ((0, u64::MAX - e.tick), k),
                })
                .collect();
            doomed.sort_unstable_by_key(|e| std::cmp::Reverse(e.0));
        }
        let mut doomed = doomed.into_iter();
        while self.bytes + bytes > budget {
            let Some((_, k)) = doomed.next() else { break };
            self.remove(k);
            self.stats.evictions += 1;
        }
        self.map.insert(
            r,
            Entry {
                value,
                bytes,
                files,
                tick,
                checked: generation,
            },
        );
        self.bytes += bytes;
        self.stats.inserts += 1;
    }

    /// Forget every item that names file `id`.
    pub fn drop_file(&mut self, id: FileId) {
        let gone: Vec<ItemRef> = self
            .map
            .iter()
            .filter(|(_, e)| e.files.iter().any(|(_, f)| *f == Some(id)))
            .map(|(k, _)| *k)
            .collect();
        for k in gone {
            self.remove(k);
        }
    }
}
