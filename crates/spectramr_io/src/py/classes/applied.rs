//! What a loader pass did with its batches' memory, read back through `PlanePass`: the largest
//! slab a batch needed (a diagnostic high-water mark) and how batches were placed. The mode is
//! set by the code that did the placement, so it reports what ran, not what was asked for.

use super::slab::Dest;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

/// How a pass's batches were placed, from the plain default to the most direct.
#[derive(Clone, Copy)]
pub enum Mode {
    /// Pageable batches (no pinning, or a pass that never pinned).
    Pageable,
    /// A `collate_fn`'s batch pinned once per distinct storage (`transfer.pin_batch`).
    PinBatch,
    /// A `collate_fn` that wrote into its batch's slab (`out_slots`).
    OutSlots,
    /// The native collate carving a pinned slab.
    NativeSlab,
}

const NAMES: [&str; 4] = ["pageable", "pin_batch", "out_slots", "native_slab"];

pub struct Applied {
    slab_bytes: AtomicUsize,
    mode: AtomicU8,
}

impl Default for Applied {
    fn default() -> Self {
        Self {
            slab_bytes: AtomicUsize::new(0),
            mode: AtomicU8::new(Mode::Pageable as u8),
        }
    }
}

impl Applied {
    pub fn slab_bytes(&self) -> usize {
        self.slab_bytes.load(Ordering::Relaxed)
    }

    /// A batch needed `n` bytes of slab.
    pub fn grow(&self, n: usize) {
        self.slab_bytes.fetch_max(n, Ordering::Relaxed);
    }

    pub fn set(&self, m: Mode) {
        self.mode.store(m as u8, Ordering::Relaxed);
    }

    pub fn mode(&self) -> &'static str {
        NAMES[usize::from(self.mode.load(Ordering::Relaxed))]
    }

    /// A native collate's batch into `dest`: only a pinned destination counts, and it is a slab
    /// once one was carved (the pass's first batch is served per buffer).
    pub fn native(&self, dest: &Dest<'_>) {
        if dest.is_pinned() {
            self.grow(dest.need());
            if dest.range().is_some() {
                self.set(Mode::NativeSlab);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_pass_is_pageable_until_something_else_ran() {
        let a = Applied::default();
        assert_eq!((a.mode(), a.slab_bytes()), ("pageable", 0));
        for (m, name) in [
            (Mode::PinBatch, "pin_batch"),
            (Mode::OutSlots, "out_slots"),
            (Mode::NativeSlab, "native_slab"),
        ] {
            a.set(m);
            assert_eq!(a.mode(), name);
        }
    }

    #[test]
    fn the_slab_high_water_mark_only_grows() {
        let a = Applied::default();
        for n in [512, 256, 1024, 0] {
            a.grow(n);
        }
        assert_eq!(a.slab_bytes(), 1024);
    }
}
