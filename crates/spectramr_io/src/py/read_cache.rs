//! The reader cache from Python: set this process's budget, read its counters, drop a file.

use super::core::{read_cache, read_cache_ahead, read_cache_device as device, read_cache_tier};
use super::read::to_py;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::PathBuf;

/// Set this process's reader-cache budget in bytes (0 = off). The first call wins; a different
/// value later raises `ValueError`. A DataLoader worker calls it from its `worker_init_fn`.
#[pyfunction]
fn reader_cache_configure(budget_bytes: u64) -> PyResult<()> {
    read_cache::configure(budget_bytes).map_err(|e| to_py("reader cache", e))
}

/// Set this process's memo budget in bytes (0 = off, 64 MiB when never set): what the readers keep of
/// file metadata, such as the headers of DICOM folders. The first call wins; a different value later
/// raises `ValueError`.
#[pyfunction]
fn reader_cache_configure_memo(budget_bytes: u64) -> PyResult<()> {
    read_cache::configure_memo(budget_bytes).map_err(|e| to_py("reader cache", e))
}

/// Set this process's item-tier budget in bytes (0 = off) and the item tier's eviction policy
/// (`'belady'` or `'lru'`; anything else raises). Decoded blocks are always least recently used.
/// The first call wins; a different value later raises `ValueError`.
#[pyfunction]
#[pyo3(signature = (budget_bytes, item_policy = "belady"))]
fn reader_cache_configure_items(budget_bytes: u64, item_policy: &str) -> PyResult<()> {
    read_cache_tier::configure_items(budget_bytes, item_policy)
        .map_err(|e| to_py("reader cache", e))
}

/// Set this process's read-ahead depth in loader batches (0 = off): while a batch is served, the
/// items of the next `batches` batches that the item tier does not hold are hinted to the kernel.
/// The first call wins; a different value later raises `ValueError`.
#[pyfunction]
fn reader_cache_configure_readahead(batches: u64) -> PyResult<()> {
    read_cache_ahead::configure_readahead(batches).map_err(|e| to_py("reader cache", e))
}

/// What this process's reader cache was configured with, for a run's provenance: whether it was
/// configured, the chunk, body and memo budgets, the block eviction (`'lru'`), the item budget and
/// `item_policy`, the racy window in ns, the read-ahead depth and the device item budget.
#[pyfunction]
fn reader_cache_provenance(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("configured", read_cache::configured())?;
    d.set_item("chunk_budget_bytes", read_cache::chunk_budget())?;
    d.set_item("body_budget_bytes", read_cache::budget())?;
    d.set_item("memo_budget_bytes", read_cache::memo_budget())?;
    d.set_item("block_eviction", "lru")?;
    d.set_item("item_budget_bytes", read_cache_tier::item_budget())?;
    d.set_item("item_policy", read_cache_tier::item_policy_name())?;
    d.set_item("racy_window_ns", read_cache::RACY_NS)?;
    d.set_item("readahead_batches", read_cache_ahead::readahead())?;
    d.set_item("device_item_budget_bytes", device::budget())?;
    Ok(d)
}

/// This process's counters: hits, misses, inserts, evictions, oversize, stale, bytes_resident,
/// budget_bytes; the item tier's as `item_*` (with `item_policy`), the memo slot's as `memo_*`.
#[pyfunction]
fn reader_cache_stats(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let s = read_cache::stats();
    let d = PyDict::new(py);
    for (k, v) in [
        ("hits", s.hits),
        ("misses", s.misses),
        ("inserts", s.inserts),
        ("evictions", s.evictions),
        ("oversize", s.oversize),
        ("stale", s.stale),
        ("bytes_resident", s.bytes_resident),
        ("budget_bytes", s.budget_bytes),
    ] {
        d.set_item(k, v)?;
    }
    let (m, resident, budget) = read_cache::memo_stats();
    for (k, v) in [
        ("memo_hits", m.hits),
        ("memo_misses", m.misses),
        ("memo_inserts", m.inserts),
        ("memo_evictions", m.evictions),
        ("memo_oversize", m.oversize),
        ("memo_racy", m.racy),
        ("memo_bytes_resident", resident),
        ("memo_budget_bytes", budget),
    ] {
        d.set_item(k, v)?;
    }
    let (t, resident, budget) = read_cache_tier::item_stats();
    for (k, v) in [
        ("item_hits", t.hits),
        ("item_misses", t.misses),
        ("item_inserts", t.inserts),
        ("item_evictions", t.evictions),
        ("item_bypassed", t.bypassed),
        ("item_oversize", t.oversize),
        ("item_stale", t.stale),
        ("item_racy", t.racy),
        ("item_unscheduled", t.unscheduled),
        ("item_bytes_resident", resident),
        ("item_budget_bytes", budget),
    ] {
        d.set_item(k, v)?;
    }
    d.set_item("item_policy", read_cache_tier::item_policy_name())?;
    let (hinted, bytes, failed, nanos) = read_cache_ahead::stats();
    d.set_item("readahead_items", hinted)?;
    d.set_item("readahead_bytes", bytes)?;
    d.set_item("readahead_failed", failed)?;
    d.set_item("readahead_ns", nanos)?;
    super::read_cache_device::stats_into(&d)?;
    Ok(d)
}

/// Wait until every read-ahead hint submitted so far has run, so `reader_cache_stats()` counts them.
#[pyfunction]
fn reader_cache_flush_readahead(py: Python<'_>) {
    py.detach(read_cache_ahead::flush);
}

/// Drop every cached block and handle of the file at `path`.
#[pyfunction]
fn reader_cache_invalidate(py: Python<'_>, path: PathBuf) {
    py.detach(|| read_cache::invalidate(&path));
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reader_cache_configure, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_configure_memo, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_configure_items, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_provenance, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_configure_readahead, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_flush_readahead, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_invalidate, m)?)?;
    Ok(())
}
