//! The loader's side of the device item tier (`core::read_cache_device`): a pass whose batches the
//! default collate builds from `dataset[i]`, created inside a device consumer's scope, reads each
//! item inside a hole scope, so an item the consumer holds on the device arrives hollow (zero
//! arrays). Such a batch is handed out only as a `device_items.HoledBatch`, which refuses every
//! access but `spectramr_io.to_device`; that fills each hole from the device copy and admits each
//! listed miss.
//!
//! An item is listed only when `dataset[i]` handed back the very object the index built: a
//! dataset that transforms or copies it would carry the zeros, or a transformed value, into the
//! batch. The first such item turns holes off for the pass and is read again whole.

use super::super::super::core::read_cache_device as device;
use super::item_collate::Host;
use pyo3::prelude::*;
use pyo3::types::PyList;
use std::sync::atomic::{AtomicBool, Ordering};

const ATTR: &str = "_plane_device";

pub struct Holes {
    on: AtomicBool,
}

impl Holes {
    /// `eligible`: the default collate builds the batch from `dataset[i]` (no stock lift, no
    /// `collate_fn`, no queue visit). Holes are produced only when the pass is also created inside
    /// a device consumer's scope (`DevicePrefetcher`), so a plain loop never sees one.
    pub fn new(eligible: bool) -> Holes {
        Holes {
            on: AtomicBool::new(eligible && device::budget() > 0 && device::consumer()),
        }
    }

    /// `get(py)` (the item read), inside a hole scope while holes are on.
    pub fn read<'py>(
        &self,
        py: Python<'py>,
        get: impl Fn(Python<'py>) -> PyResult<Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        if !self.on.load(Ordering::Relaxed) {
            return get(py);
        }
        let (item, seen) = device::with_holes(|| get(py));
        let Some(o) = seen else {
            return item;
        };
        let item = match item {
            Ok(item) => item,
            Err(e) => {
                if o.hole {
                    device::release(o.r);
                }
                return Err(e);
            }
        };
        if o.object == item.as_ptr() as usize {
            item.setattr(ATTR, (o.r.0, o.r.1, o.hole))?;
            return Ok(item);
        }
        self.on.store(false, Ordering::Relaxed);
        if o.hole {
            device::release(o.r);
            return get(py);
        }
        Ok(item)
    }

    /// `batch` (from the default collate) as a `device_items.HoledBatch` carrying each slot's
    /// device entry, the one type only `spectramr_io.to_device` opens; `batch` itself when no
    /// slot has an entry.
    pub fn wrap<'py>(
        &self,
        py: Python<'py>,
        hosts: &[Host<'_>],
        batch: Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let rows = PyList::empty(py);
        for (slot, h) in hosts.iter().enumerate() {
            if let Some(e) = entry(py, h) {
                let (id, i, hole) = e.extract::<(u128, u32, bool)>()?;
                rows.append((slot, id, i, hole))?;
            }
        }
        if rows.is_empty() {
            return Ok(batch);
        }
        let holed = py
            .import("spectramr_io.device_items")?
            .getattr("HoledBatch")?;
        holed.call1((batch, rows))
    }

    /// The batch failed: unpin every hole its samples hold.
    pub fn abandon(&self, py: Python<'_>, hosts: &[Host<'_>]) {
        for h in hosts {
            if let Some(Ok((id, i, true))) = entry(py, h).map(|e| e.extract::<(u128, u32, bool)>())
            {
                device::release((id, i));
            }
        }
    }
}

fn entry<'py>(py: Python<'py>, h: &Host<'_>) -> Option<Bound<'py, PyAny>> {
    match h {
        Host::Item(item) => item.bind(py).getattr(ATTR).ok(),
        Host::Chain(..) => None,
    }
}
