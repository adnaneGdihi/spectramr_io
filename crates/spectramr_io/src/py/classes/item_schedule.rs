//! The order a loader pass reads its dataset in, handed to the reader cache (`read_cache_tier`) so
//! its Belady eviction knows each item's next use. Only a dataset served by a `DatasetIndex`
//! (its `_core`) is scheduled; any other is read unscheduled.
//!
//! The schedule is this pass's items in batch order, then the next pass's when it is known: the
//! loader's own shuffle (`spectramr_io.subjects.loader._PhiloxShuffle` at `pass + 1`, same seed),
//! used only when it reproduces this pass's order (a resumed pass is a contiguous part of it); `0..n`
//! when this pass is `0..n` or a part of it; otherwise this pass alone. The schedule decides which
//! entries stay resident and never a value, so a wrong guess costs hits only.

use super::super::super::core::read_cache_ahead::{self, Claim};
use super::super::super::core::read_cache_plan::Policy;
use super::super::super::core::read_cache_tier;
use super::super::super::transforms::stage::{DrawKey, Missing};
use super::super::datasets::DatasetIndex;
use pyo3::exceptions::PyImportError;
use pyo3::prelude::*;
use std::sync::Arc;

/// A registered schedule: the index, its items in batch order and, per batch, the position just
/// past it; and which batches were hinted (`read_cache_ahead`).
pub struct Scheduled {
    id: u128,
    core: Arc<Py<DatasetIndex>>,
    seq: Vec<u32>,
    ends: Vec<u32>,
    hinted: Claim,
    /// The pass's draws: a hint makes the same ones as the item (`item_pass`).
    root: Result<String, Missing>,
    pass: i64,
}

impl Scheduled {
    /// Batch `k` is being served: the cursor moves past it, and the items of the next batches
    /// up to the read-ahead depth that the item tier does not hold are hinted.
    pub fn advance(&self, k: usize) {
        if let Some(&end) = self.ends.get(k) {
            read_cache_tier::advance(self.id, end);
        }
        let depth = read_cache_ahead::readahead();
        if depth == 0 {
            return;
        }
        let mut todo = Vec::new();
        for j in self.hinted.take(k, depth, self.ends.len()) {
            let from = if j == 0 { 0 } else { self.ends[j - 1] as usize };
            todo.extend(
                self.seq[from..self.ends[j] as usize]
                    .iter()
                    .filter(|&&i| !read_cache_tier::resident((self.id, i)))
                    .map(|&i| i as usize),
            );
        }
        if todo.is_empty() {
            return;
        }
        let core = Arc::clone(&self.core);
        let (root, pass) = (self.root.clone(), self.pass);
        read_cache_ahead::submit(Box::new(move || {
            for i in todo {
                let key = root.clone().map(|root| DrawKey {
                    root,
                    pass,
                    sample: i.to_string(),
                });
                read_cache_ahead::hint(|| core.get().advise(i, &key));
            }
        }));
    }
}

/// Whether `part` is a contiguous run of `whole`.
fn run_of(whole: &[u32], part: &[u32]) -> bool {
    let Some(&first) = part.first() else {
        return true;
    };
    whole
        .iter()
        .position(|&x| x == first)
        .is_some_and(|s| whole.get(s..s + part.len()) == Some(part))
}

/// The loader shuffle's order of `n` items at pass `pass`; `None` when its module is absent.
fn shuffled(
    py: Python<'_>,
    n: usize,
    pass: i64,
    seed: &Bound<'_, PyAny>,
) -> PyResult<Option<Vec<u32>>> {
    let module = match py.import("spectramr_io.subjects.loader") {
        Ok(m) => m,
        Err(e) if e.is_instance_of::<PyImportError>(py) => return Ok(None),
        Err(e) => return Err(e),
    };
    let range = py.import("builtins")?.getattr("range")?.call1((n,))?;
    let sampler = module.getattr("_PhiloxShuffle")?.call1((range,))?;
    sampler.setattr("pass_index", pass)?;
    sampler.setattr("seed", seed)?;
    let mut out = Vec::with_capacity(n);
    for i in sampler.try_iter()? {
        out.push(i?.extract::<u32>()?);
    }
    Ok(Some(out))
}

/// The next pass's order of `n` items, when this pass's `flat` order identifies its sampler.
fn next_pass(
    py: Python<'_>,
    n: usize,
    flat: &[u32],
    pass: i64,
    seed: &Bound<'_, PyAny>,
) -> PyResult<Vec<u32>> {
    let seq: Vec<u32> = (0..n as u32).collect();
    if run_of(&seq, flat) {
        return Ok(seq);
    }
    if let Some(now) = shuffled(py, n, pass, seed)?
        && run_of(&now, flat)
    {
        return Ok(shuffled(py, n, pass + 1, seed)?.unwrap_or_default());
    }
    Ok(Vec::new())
}

/// Registers the schedule of a pass over `dataset` reading `batches`, when the item policy or the
/// read-ahead uses one.
pub fn register(
    py: Python<'_>,
    dataset: &Bound<'_, PyAny>,
    batches: &[Vec<usize>],
    pass: i64,
    (seed, root): (&Bound<'_, PyAny>, &Result<String, Missing>),
) -> PyResult<Option<Scheduled>> {
    if read_cache_tier::item_policy() != Policy::Belady && read_cache_ahead::readahead() == 0 {
        return Ok(None);
    }
    let Some(core) = dataset.getattr_opt("_core")? else {
        return Ok(None);
    };
    let Ok(core) = core.cast::<DatasetIndex>() else {
        return Ok(None);
    };
    let (id, n) = {
        let c = core.get();
        (c.cache_id(), c.index().entries.len())
    };
    let core = Arc::new(core.clone().unbind());
    let seq: Vec<u32> = batches.iter().flatten().map(|&i| i as u32).collect();
    let mut ends = Vec::with_capacity(batches.len());
    let mut at = 0u32;
    for b in batches {
        at += b.len() as u32;
        ends.push(at);
    }
    let mut whole = seq.clone();
    whole.extend(next_pass(py, n, &seq, pass, seed)?);
    py.detach(|| read_cache_tier::schedule(id, &whole));
    Ok(Some(Scheduled {
        id,
        core,
        seq,
        ends,
        hinted: Claim::default(),
        root: root.clone(),
        pass,
    }))
}
