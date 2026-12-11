//! The reader cache from Python: set this process's budget, read its counters, drop a file.

use super::core::read_cache;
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

/// This process's counters: hits, misses, inserts, evictions, oversize, stale, bytes_resident,
/// budget_bytes, and the memo slot's as `memo_*`.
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
    Ok(d)
}

/// Drop every cached block and handle of the file at `path`.
#[pyfunction]
fn reader_cache_invalidate(py: Python<'_>, path: PathBuf) {
    py.detach(|| read_cache::invalidate(&path));
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reader_cache_configure, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_stats, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_invalidate, m)?)?;
    Ok(())
}
