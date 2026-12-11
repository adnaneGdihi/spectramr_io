//! The block tier's access path, re-exported by `read_cache`: look a decoded block up, decode and
//! keep one, or keep one the caller decoded. Every call names the fingerprint of the block's source
//! bytes; it is computed only for a racy file (`read_cache_racy`): once when a racy block is kept,
//! and on every hit of a racy block, which is dropped and read again when the bytes changed.
//! A hit of a block that is not racy takes the lock once, as before.

use super::error::Result;
use super::read_cache::{budget_for, with};
use super::read_cache_racy::{Fingerprint, is_racy};
use super::read_cache_store::{Block, BlockKey};
use super::read_cache_tier::{current, policy};
use std::sync::Arc;

/// A cached block, counted as a hit; `None` when absent, changed under a racy identity, or the
/// cache is off for `key`.
pub fn lookup(key: &BlockKey, fp: Fingerprint<'_>) -> Option<Block> {
    if budget_for(key) == 0 {
        return None;
    }
    let reader = current();
    let hit = |i: &mut super::read_cache_store::Inner| {
        i.stats.hits += 1;
        if let Some(r) = reader.filter(|r| i.plan.scheduled(r.0)) {
            i.note_user(key, r);
        }
    };
    let (b, want) = with(|i| {
        let b = i.touch(key)?;
        let want = i.racy.get(key).copied();
        if want.is_none() {
            hit(i);
        }
        Some((b, want))
    })?;
    let Some(want) = want else {
        return Some(b);
    };
    if fp().ok() == Some(want) {
        with(hit);
        Some(b)
    } else {
        with(|i| {
            i.forget(key);
            i.stats.stale += 1;
        });
        None
    }
}

/// The block for `key` after a lookup missed: decoded outside the lock, then counted as a miss
/// and kept within the budget under one lock. A racy file's block keeps the fingerprint taken
/// before decoding, so a change during the decode shows as a mismatch later; a racy block whose
/// fingerprint cannot be taken is not kept.
fn fill(
    key: BlockKey,
    fp: Fingerprint<'_>,
    decode: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Block> {
    let budget = budget_for(&key);
    let mark = if budget > 0 && is_racy(&key.file()) {
        fp().ok().map(Some)
    } else {
        Some(None)
    };
    let b = decode().map(Arc::new);
    if budget > 0 {
        let (reader, policy) = (current(), policy());
        with(|i| {
            i.stats.misses += 1;
            if let Some(r) = reader.filter(|r| i.plan.scheduled(r.0)) {
                i.note_user(&key, r);
            }
            if let (Ok(b), Some(mark)) = (&b, mark) {
                i.insert(key, b.clone(), budget, policy, mark);
            }
        });
    }
    b
}

/// The block for `key`: cached, or decoded outside the lock and kept within the budget. Only a
/// block the caller will read again belongs here (a chunk used partly, a whole gzip stream).
pub fn decoded(
    key: BlockKey,
    fp: Fingerprint<'_>,
    decode: impl FnOnce() -> Result<Vec<u8>>,
) -> Result<Block> {
    match lookup(&key, fp) {
        Some(b) => Ok(b),
        None => fill(key, fp, decode),
    }
}

/// Keep `bytes`, already decoded by the caller, as the block of `key` (counted as a miss).
pub fn keep(key: BlockKey, fp: Fingerprint<'_>, bytes: Vec<u8>) {
    let _ = fill(key, fp, || Ok(bytes));
}
