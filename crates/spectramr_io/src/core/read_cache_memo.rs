//! The reader cache's memo slot: typed values a reader derives from a file and reuses (a DICOM
//! series' index, a gzip stream's seek index), keyed by `MemoKey` and kept under their own byte
//! budget beside the decoded blocks. No locking here; `read_cache` owns the one lock and the fork
//! reset, so a forked child starts with no memo.
//!
//! - Budget: `read_cache::configure_memo`, else [`DEFAULT_MEMO_BUDGET`]; 0 = off (every call
//!   builds). The charge is the caller's `cost_bytes`; a value costing more than the budget is
//!   built, returned and not kept (`oversize`). Eviction: least recently used.
//! - Staleness is the value's own business: a memo is kept until evicted, invalidated through its
//!   file (`invalidate`, `note_path`) or the process forks; a value that can go stale carries the
//!   fingerprint it checks. A value whose source changed within the racy window
//!   (`read_cache::is_racy`) is built and not kept, since its key cannot see a same-tick change.

use super::read_cache_store::FileId;
use std::any::Any;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// The memo budget when this process configured none: metadata-sized.
pub const DEFAULT_MEMO_BUDGET: u64 = 64 << 20;

/// What a memo is about. Extend with a variant per kind of derived value.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MemoKey {
    /// The series index of the DICOM directory at this path, under the reader's stamp of its
    /// listing: a changed directory carries a new stamp, so its old entry is never matched again
    /// and ages out.
    DicomSeries(PathBuf, u64),
    /// One volume of the DICOM folder or file at this path, as the caller named it, under the
    /// path's own identity: a file added, removed or renamed gives a new key.
    DicomVolume(PathBuf, Option<String>, FileId),
    /// The seek index of the gzip stream of this file.
    GzIndex(FileId),
}

impl MemoKey {
    fn names(&self, path: &Path, id: Option<FileId>) -> bool {
        match self {
            MemoKey::DicomSeries(p, _) | MemoKey::DicomVolume(p, ..) => p == path,
            MemoKey::GzIndex(f) => Some(*f) == id,
        }
    }
}

pub type Memo = Arc<dyn Any + Send + Sync>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MemoStats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub oversize: u64,
    /// Values built from a source changed within the racy window, returned and not kept.
    pub racy: u64,
}

#[derive(Default)]
pub struct Memos {
    map: HashMap<MemoKey, (Memo, u64, u64)>,
    pub bytes: u64,
    pub stats: MemoStats,
}

impl Memos {
    /// The memo of `key`, made recent at `tick`.
    pub fn get(&mut self, key: &MemoKey, tick: u64) -> Option<Memo> {
        let (m, _, at) = self.map.get_mut(key)?;
        *at = tick;
        Some(m.clone())
    }

    /// Keep `m` (costing `cost`) as the memo of `key` within `budget`, unless one is there
    /// already, which wins and is returned; the least recently used memos make room.
    pub fn put(&mut self, key: MemoKey, m: Memo, cost: u64, tick: u64, budget: u64) -> Memo {
        if let Some((kept, _, at)) = self.map.get_mut(&key) {
            *at = tick;
            return kept.clone();
        }
        if cost > budget {
            self.stats.oversize += 1;
            return m;
        }
        while self.bytes + cost > budget {
            let Some(old) = self
                .map
                .iter()
                .min_by_key(|(_, e)| e.2)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.remove(&old);
            self.stats.evictions += 1;
        }
        self.map.insert(key, (m.clone(), cost, tick));
        self.bytes += cost;
        self.stats.inserts += 1;
        m
    }

    fn remove(&mut self, key: &MemoKey) {
        if let Some((_, cost, _)) = self.map.remove(key) {
            self.bytes -= cost;
        }
    }

    /// Forget every memo about the file at `path` or of identity `id`.
    pub fn drop_file(&mut self, path: &Path, id: Option<FileId>) {
        let gone: Vec<MemoKey> = self
            .map
            .keys()
            .filter(|k| k.names(path, id))
            .cloned()
            .collect();
        for k in gone {
            self.remove(&k);
        }
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}
