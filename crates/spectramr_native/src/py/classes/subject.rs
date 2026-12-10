//! `SubjectCore`: the dict-based core of the plane's `Subject` (`data/volumes/subject.py`).
//!
//! Entries are images (`ImageCore`) and arbitrary metadata values, in insertion order; item
//! access and `__dict__` attributes stay in sync through `update_attributes`, as the owner's. The
//! history (`applied_transforms`) is a list in `__dict__`. `draws` counts the random draws made
//! on this subject, so each draw of a chain gets its own stream key; it travels with copies and
//! pickles. `_plane_copy` is the copy the transform protocol makes: images copy-on-write
//! (`shared`) or deep, metadata deep-copied through one memo. `links` are the dataset item's
//! declared aliases (`collate::links`), which the collate reads; they and their in-place-write
//! watch (`link_watch`) travel with copies, not with pickles.

use super::super::super::collate::links::Links;
use super::link_watch::Watches;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

mod methods;

#[pyclass(name = "SubjectCore", module = "spectramr_native", subclass, extends = PyDict, frozen)]
pub struct SubjectCore {
    pub(super) draws: AtomicU64,
    links: Mutex<Links>,
    watches: Mutex<Watches>,
}

pub fn dict<'a, 'py>(slf: &'a Bound<'py, SubjectCore>) -> PyResult<&'a Bound<'py, PyDict>> {
    Ok(slf.as_any().cast::<PyDict>()?)
}

impl SubjectCore {
    pub fn set_draws(&self, n: u64) {
        self.draws.store(n, Ordering::Relaxed);
    }

    pub fn draws(&self) -> u64 {
        self.draws.load(Ordering::Relaxed)
    }

    pub fn links(&self) -> Links {
        self.links.lock().unwrap_or_else(|p| p.into_inner()).clone()
    }

    /// Unchecked: for a copy of a subject whose links were checked.
    pub fn put_links(&self, value: Links) {
        *self.links.lock().unwrap_or_else(|p| p.into_inner()) = value;
    }

    /// The links' in-place-write watch (`link_watch`).
    pub fn watches(&self) -> Watches {
        self.watches
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()
    }

    pub fn put_watches(&self, value: Watches) {
        *self.watches.lock().unwrap_or_else(|p| p.into_inner()) = value;
    }
}
