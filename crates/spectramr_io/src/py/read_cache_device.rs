//! The device item tier from Python (`core::read_cache_device`): its budget, and the calls
//! `spectramr_io.device_items` makes as the consumer that holds the device bytes.

use super::core::read_cache_device as device;
use super::read::to_py;
use pyo3::prelude::*;
use pyo3::types::PyDict;

/// Set this process's device item budget in bytes of accelerator memory (0 = off). The first call
/// wins; a different value later raises `ValueError`. A pass created inside `DevicePrefetcher`
/// then serves held items as holes, in batches only `spectramr_io.to_device` opens
/// (`spectramr_io.device_items`).
#[pyfunction]
fn reader_cache_configure_device_items(budget_bytes: u64) -> PyResult<()> {
    device::configure(budget_bytes).map_err(|e| to_py("reader cache", e))
}

/// Mark this thread as a device consumer (`DevicePrefetcher`) while a loader pass is created, so
/// that pass may produce holes; returns the previous mark.
#[pyfunction]
fn _device_items_consumer(on: bool) -> bool {
    device::set_consumer(on)
}

/// Admit item `(index_id, item)` of `nbytes` device bytes; False: do not keep it.
#[pyfunction]
fn _device_items_admit(index_id: u128, item: u32, nbytes: u64) -> bool {
    device::admit((index_id, item), nbytes)
}

/// One hole of item `(index_id, item)` was filled.
#[pyfunction]
fn _device_items_release(index_id: u128, item: u32) {
    device::release((index_id, item));
}

/// The items evicted or dropped since the last call, whose device bytes the consumer frees.
#[pyfunction]
fn _device_items_drain() -> Vec<(u128, u32)> {
    device::drain()
}

/// The device tier's counters into the stats dict, as `device_*`.
pub fn stats_into(d: &Bound<'_, PyDict>) -> PyResult<()> {
    let (s, resident, pinned) = device::stats();
    for (k, v) in [
        ("device_holes", s.holes),
        ("device_admitted", s.admitted),
        ("device_declined", s.declined),
        ("device_evictions", s.evictions),
        ("device_stale", s.stale),
        ("device_racy", s.racy),
        ("device_bytes_resident", resident),
        ("device_pinned", pinned),
        ("device_budget_bytes", device::budget()),
    ] {
        d.set_item(k, v)?;
    }
    Ok(())
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_device_items_consumer, m)?)?;
    m.add_function(wrap_pyfunction!(reader_cache_configure_device_items, m)?)?;
    m.add_function(wrap_pyfunction!(_device_items_admit, m)?)?;
    m.add_function(wrap_pyfunction!(_device_items_release, m)?)?;
    m.add_function(wrap_pyfunction!(_device_items_drain, m)?)
}
