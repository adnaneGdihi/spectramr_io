//! The M4Raw shift memo: the estimates of `kernels::repetition::register` kept by the family that
//! reads the files they are estimated on (a stage opens no file, B5).
//!
//! [`ShiftMemo`] keeps each estimate for the life of one dataset (owner ruling 2026-12-06: in
//! memory, never on disk). Key: the route and the ordered paths of the repetitions that loaded (the
//! first is the reference, and a partial load changes it), checked against each file's
//! [`FileId`], so a rewritten file is estimated again. The precision plan and options are fixed per
//! dataset. A lookup and an insert lock the map; the estimate runs outside the lock, so threads
//! missing the same key at once each estimate (at most one estimate per such thread) and the first
//! insert wins; every result is the same bytes. An `Err` is not kept. Memory, unbounded by design
//! as the index it serves: entries (distinct loaded tuples, one per group and route unless reads
//! fail) x (N x (16 + 64 + 24 + path length) + 96) bytes for N repetitions. A pickled dataset
//! rebuilds empty; a forked child keeps the parent's entries, still valid for the same files.

use super::super::core::error::{Error, Result};
use super::super::core::read_cache::FileId;
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

/// The route (`true` for a slice entry) and the loaded repetitions' paths in load order.
type MemoKey = (bool, Vec<String>);
type Held = HashMap<MemoKey, (Vec<FileId>, Arc<[(f64, f64)]>)>;

/// One dataset's estimated shifts by loaded tuple; see the module doc.
#[derive(Default)]
pub struct ShiftMemo {
    held: Mutex<Held>,
    estimates: AtomicUsize,
}

impl ShiftMemo {
    fn lock(&self) -> Result<MutexGuard<'_, Held>> {
        self.held
            .lock()
            .map_err(|_| Error::Runtime("the M4Raw shift memo was poisoned".into()))
    }

    /// How many times `estimate` ran.
    pub fn estimates(&self) -> usize {
        self.estimates.load(Ordering::Relaxed)
    }

    /// The kept shifts of `paths`, else `estimate()` kept (unless a file cannot be stat'ed).
    pub fn get_or(
        &self,
        sliced: bool,
        paths: Vec<String>,
        estimate: impl FnOnce() -> Result<Vec<(f64, f64)>>,
    ) -> Result<Arc<[(f64, f64)]>> {
        let ids: Option<Vec<FileId>> = paths
            .iter()
            .map(|p| FileId::stat(Path::new(p)).ok())
            .collect();
        let key = (sliced, paths);
        if let Some(ids) = &ids
            && let Some((kept, s)) = self.lock()?.get(&key)
            && kept == ids
        {
            return Ok(s.clone());
        }
        self.estimates.fetch_add(1, Ordering::Relaxed);
        let s: Arc<[(f64, f64)]> = estimate()?.into();
        let Some(ids) = ids else {
            return Ok(s);
        };
        let mut g = self.lock()?;
        match g.get(&key) {
            Some((kept, first)) if *kept == ids => Ok(first.clone()),
            _ => {
                g.insert(key, (ids, s.clone()));
                Ok(s)
            }
        }
    }
}
