//! Batch drivers: one slab of `out` per sample on scoped threads, each sample drawn with
//! its own Philox stream keyed by its index.

use super::super::super::core::error::Error;
use super::super::super::core::scoped_par;
use super::super::philox::Philox;
use super::mask::MaskProblem;
use super::sampler::{Geometry, ORDER_STREAM, Scratch};
use std::cell::RefCell;
use std::sync::atomic::{AtomicU32, Ordering};

thread_local! {
    /// Per-thread scratch, reused by every sample the thread draws.
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

/// `f(sample, slab)` for every `h * w` slab of `out`, on scoped threads (inline for one sample).
/// Sample `b` is keyed by its index alone, so the bytes do not depend on the thread count.
fn for_each_sample(
    out: &mut [bool],
    hw: usize,
    f: impl Fn(u64, &mut Scratch, &mut [bool]) + Sync,
) -> Result<(), String> {
    if out.len() == hw {
        // One sample (the per-item loader draw) runs inline and never fixes the thread count.
        SCRATCH.with_borrow_mut(|s| f(0, s, out));
        return Ok(());
    }
    let samples: Vec<u64> = (0..(out.len() / hw.max(1)) as u64).collect();
    scoped_par::try_for_each_slab(out, hw, &samples, |&b, slab| {
        SCRATCH.with_borrow_mut(|s| f(b, s, slab));
        Ok::<(), Error>(())
    })
    .map_err(|e| e.to_string())
}

/// Saturated sets for samples `first_index..first_index + B` into `out` (`B * h * w`).
pub fn saturate_batch_into(
    g: &Geometry,
    seed: u64,
    first_index: u64,
    out: &mut [bool],
) -> Result<(), String> {
    for_each_sample(out, g.h * g.w, |b, s, kept| {
        let mut rng = Philox::new(seed, ORDER_STREAM, first_index + b);
        g.saturate(&mut rng, &mut s.order, &mut s.blocked, kept);
    })
}

/// Masks for samples `first_index..first_index + B`; `topups[b]` counts the bins added
/// uniformly because sample `b`'s saturated set was short.
pub fn draw_batch_into(
    p: &MaskProblem,
    seed: u64,
    first_index: u64,
    out: &mut [bool],
    topups: &mut [u32],
) -> Result<(), String> {
    let counts: Vec<AtomicU32> = topups.iter().map(|_| AtomicU32::new(0)).collect();
    for_each_sample(out, p.geom.h * p.geom.w, |b, s, mask| {
        let t = p.draw(seed, first_index + b, s, mask);
        counts[b as usize].store(t, Ordering::Relaxed);
    })?;
    for (t, c) in topups.iter_mut().zip(counts) {
        *t = c.into_inner();
    }
    Ok(())
}
