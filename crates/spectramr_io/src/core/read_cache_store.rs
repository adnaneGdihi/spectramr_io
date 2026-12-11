//! The reader cache's store: file identity, block keys, the byte-budgeted decoded blocks with the
//! items that read each, the item tier (`read_cache_items`), the memos (`read_cache_memo`) and the
//! open-handle map. Eviction follows the policy (`read_cache_plan`). No locking here;
//! `read_cache` owns the one lock and fork.

use super::body::Encoding;
use super::error::Result;
use super::read_cache_items::Items;
use super::read_cache_memo::Memos;
use super::read_cache_plan::{ItemRef, Plan, Policy, belady_victims, rank};
use std::any::Any;
use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::fs::{File, Metadata};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// What a file is, from one `stat`: a rewrite in place changes `ctime` even when the writer puts
/// size and `mtime` back, and a rename over the path changes `ino`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FileId {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i128,
    pub ctime_ns: i128,
}

impl FileId {
    pub fn of_meta(m: &Metadata) -> Self {
        let ns = |s: i64, n: i64| i128::from(s) * 1_000_000_000 + i128::from(n);
        FileId {
            dev: m.dev(),
            ino: m.ino(),
            size: m.size(),
            mtime_ns: ns(m.mtime(), m.mtime_nsec()),
            ctime_ns: ns(m.ctime(), m.ctime_nsec()),
        }
    }

    /// The identity of the open descriptor (`fstat`), so it describes the bytes that are read.
    pub fn of(file: &File) -> Result<Self> {
        Ok(Self::of_meta(&file.metadata()?))
    }

    pub fn stat(path: &Path) -> Result<Self> {
        Ok(Self::of_meta(&std::fs::metadata(path)?))
    }

    /// The identity as one text, equal exactly when the identities are equal.
    pub fn token(&self) -> String {
        format!(
            "{}:{}:{}:{}:{}",
            self.dev, self.ino, self.size, self.mtime_ns, self.ctime_ns
        )
    }
}

/// A decoded block: keyed by the resolved storage address, never by the caller's selector.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum BlockKey {
    /// A filtered chunk of dataset `name` at file address `addr`, decoded.
    H5Chunk(FileId, Arc<str>, u64),
    /// A whole `.nii.gz` stream, inflated.
    Inflated(FileId),
    /// A MetaImage or NRRD compressed body, inflated: every field that decides its bytes.
    Body(FileId, BodyKey),
}

/// What decides a cached body's bytes besides the file: where the stream starts, how it is
/// encoded and how long it is, and which decoded range the header selects.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BodyKey {
    pub start: u64,
    pub encoding: Encoding,
    pub packed: u64,
    pub decoded_skip: u64,
    pub raw_len: u64,
}

impl BlockKey {
    pub fn file(&self) -> FileId {
        match self {
            BlockKey::H5Chunk(id, ..) | BlockKey::Inflated(id) | BlockKey::Body(id, _) => *id,
        }
    }
}

pub type Block = Arc<Vec<u8>>;
pub type Handle = Arc<dyn Any + Send + Sync>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub hits: u64,
    pub misses: u64,
    pub inserts: u64,
    pub evictions: u64,
    pub oversize: u64,
    /// Blocks not kept because each resident one is read sooner (Belady).
    pub bypassed: u64,
    /// Racy blocks dropped because their source bytes changed (`read_cache_racy`).
    pub stale: u64,
    pub bytes_resident: u64,
    pub budget_bytes: u64,
}

pub struct Inner {
    pub pid: u32,
    tick: u64,
    blocks: HashMap<BlockKey, (Block, u64)>,
    /// LRU order: tick of last use -> block.
    pub order: BTreeMap<u64, BlockKey>,
    pub bytes: u64,
    pub handles: HashMap<FileId, (Handle, u64)>,
    pub by_path: HashMap<PathBuf, FileId>,
    pub stats: Stats,
    pub memos: Memos,
    /// The items that read each block, learned as they read it.
    users: HashMap<BlockKey, Vec<ItemRef>>,
    /// Each block's next read position, per plan generation (`next_use`).
    next_memo: RefCell<HashMap<BlockKey, (u64, Option<u32>)>>,
    pub plan: Plan,
    pub items: Items,
    /// The source fingerprint of each racy block (`read_cache_racy`).
    pub racy: HashMap<BlockKey, u64>,
}

impl Inner {
    pub fn new() -> Self {
        Inner {
            pid: std::process::id(),
            tick: 0,
            blocks: HashMap::new(),
            order: BTreeMap::new(),
            bytes: 0,
            handles: HashMap::new(),
            by_path: HashMap::new(),
            stats: Stats::default(),
            memos: Memos::default(),
            users: HashMap::new(),
            next_memo: RefCell::new(HashMap::new()),
            plan: Plan::default(),
            items: Items::default(),
            racy: HashMap::new(),
        }
    }

    pub fn next(&mut self) -> u64 {
        self.tick += 1;
        self.tick
    }

    /// The last tick handed out.
    pub fn tick(&self) -> u64 {
        self.tick
    }

    pub fn touch(&mut self, key: &BlockKey) -> Option<Block> {
        let t = self.next();
        let (b, at) = self.blocks.get_mut(key)?;
        let (b, old) = (b.clone(), std::mem::replace(at, t));
        self.order.remove(&old);
        self.order.insert(t, key.clone());
        Some(b)
    }

    /// Item `r` read block `key`: its next use is now at most `r`'s.
    pub fn note_user(&mut self, key: &BlockKey, r: ItemRef) {
        let u = self.users.entry(key.clone()).or_default();
        if !u.contains(&r) {
            u.push(r);
            self.next_memo.get_mut().remove(key);
        }
    }

    /// Positions until block `key` is read again. A block read by one index keeps the absolute
    /// position, which stays exact until the cursor passes it, so a Belady window does not
    /// re-scan the readers of every block on every insert.
    fn next_use(&self, key: &BlockKey) -> Option<u64> {
        let users = self.users.get(key).map_or(&[][..], Vec::as_slice);
        let id = users.first()?.0;
        if users.iter().any(|r| r.0 != id) {
            return self.plan.next_of(users);
        }
        let cursor = self.plan.cursor(id)?;
        let generation = self.plan.generation;
        let mut memo = self.next_memo.borrow_mut();
        let at = match memo.get(key) {
            Some(&(g, at)) if g == generation && at.is_none_or(|p| p >= cursor) => at,
            _ => {
                let at = self.plan.next_at_of(id, users);
                memo.insert(key.clone(), (generation, at));
                at
            }
        };
        at.map(|p| u64::from(p - cursor))
    }

    /// Drop the block of `key`.
    pub fn forget(&mut self, key: &BlockKey) {
        if let Some((b, at)) = self.blocks.remove(key) {
            self.order.remove(&at);
            self.bytes -= b.len() as u64;
        }
        self.racy.remove(key);
    }

    /// Keep `b` as the block of `key` within `budget`; `racy` is its source fingerprint when its
    /// file's identity is ambiguous.
    pub fn insert(
        &mut self,
        key: BlockKey,
        b: Block,
        budget: u64,
        policy: Policy,
        racy: Option<u64>,
    ) {
        let n = b.len() as u64;
        if self.blocks.contains_key(&key) {
            return;
        }
        if n > budget {
            self.stats.oversize += 1;
            return;
        }
        let t = self.next();
        // Belady ranks the least recently used residents a window at a time (`belady_victims`).
        let mut doomed: Vec<BlockKey> = Vec::new();
        if policy == Policy::Belady && self.bytes + n > budget {
            let found = belady_victims(
                self.order.iter().map(|(at, k)| (*at, k)),
                |k| self.next_use(k),
                |k| self.blocks.get(k).map_or(0, |(b, _)| b.len() as u64),
                self.bytes + n - budget,
                rank(self.next_use(&key), t),
            );
            match found {
                Some(d) => doomed = d,
                None => {
                    self.stats.bypassed += 1;
                    return;
                }
            }
        }
        if let Some(fp) = racy {
            self.racy.insert(key.clone(), fp);
        }
        self.order.insert(t, key.clone());
        self.blocks.insert(key, (b, t));
        self.bytes += n;
        self.stats.inserts += 1;
        let mut doomed = doomed.into_iter();
        while self.bytes > budget {
            let k = match policy {
                Policy::Lru => self.order.first_key_value().map(|(_, k)| k.clone()),
                Policy::Belady => doomed
                    .next()
                    .or_else(|| self.order.first_key_value().map(|(_, k)| k.clone())),
            };
            let Some(k) = k else { break };
            if self.blocks.contains_key(&k) {
                self.forget(&k);
                self.stats.evictions += 1;
            }
        }
    }

    /// Forget every block and the handle of `id`.
    pub fn drop_file(&mut self, id: FileId) {
        self.handles.remove(&id);
        self.users.retain(|k, _| k.file() != id);
        self.next_memo.get_mut().retain(|k, _| k.file() != id);
        self.items.drop_file(id);
        let gone: Vec<(BlockKey, u64)> = self
            .blocks
            .iter()
            .filter(|(k, _)| k.file() == id)
            .map(|(k, (_, t))| (k.clone(), *t))
            .collect();
        for (k, t) in gone {
            self.order.remove(&t);
            self.racy.remove(&k);
            if let Some((b, _)) = self.blocks.remove(&k) {
                self.bytes -= b.len() as u64;
            }
        }
    }

    /// `path` now names `id`; what an earlier version of the file left behind is dropped.
    pub fn note_path(&mut self, path: &Path, id: FileId) {
        if let Some(old) = self.by_path.insert(path.to_path_buf(), id)
            && old != id
        {
            self.drop_file(old);
            self.memos.drop_file(path, Some(old));
        }
    }
}
