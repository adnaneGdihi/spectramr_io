//! Pinned staging for the host tables a device call uploads. A copy from pageable memory makes
//! the driver wait for the stream to drain before it returns, so every call stalled the host on
//! the previous call's GPU work. Tables are packed instead into a ring of pinned slots per
//! (context, stream), each slot's memory taken from torch's caching host allocator through the
//! hook the Python layer installs; one call leases one slot, and a slot is leased again only after
//! the event recorded behind its last copy has fired. With no hook (pure-Rust callers) the
//! upload stays pageable.

use super::super::super::core::error::{Error, Result};
use cudarc::driver::sys;
use std::any::Any;
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Most slots per (context, stream): how many calls the host may run ahead of the stream before
/// it waits for the oldest slot's copies. A slot is reused once its copies are done.
const MAX_SLOTS: usize = 32;
/// Smallest slot; a slot grows to the largest call it has served.
const MIN_SLOT: usize = 64 << 10;

/// Pinned host bytes: the host address and whatever keeps them alive (a torch tensor).
pub type Pinned = (u64, Box<dyn Any + Send>);
type Alloc = Box<dyn Fn(usize) -> Result<Pinned> + Send + Sync>;

fn alloc() -> &'static OnceLock<Alloc> {
    static A: OnceLock<Alloc> = OnceLock::new();
    &A
}

/// Install the pinned allocator (once per process; a later call is ignored).
pub fn set_pinned_allocator(f: impl Fn(usize) -> Result<Pinned> + Send + Sync + 'static) {
    let _ = alloc().set(Box::new(f));
}

#[derive(Default)]
struct Slot {
    host: u64,
    cap: usize,
    keep: Option<Box<dyn Any + Send>>,
    /// Buffers a growing call replaced; they free when the slot is next leased.
    retired: Vec<Box<dyn Any + Send>>,
    event: usize,
    /// Held by a live call (`Launch`), which may still pack tables into it.
    leased: bool,
}

#[derive(Default)]
struct Ring {
    slots: Vec<Slot>,
    next: usize,
}

type Rings = Mutex<HashMap<(usize, u64), Ring>>;

fn rings() -> &'static Rings {
    static R: OnceLock<Rings> = OnceLock::new();
    R.get_or_init(|| Mutex::new(HashMap::new()))
}

/// One call's slot in its ring and the bytes already packed into it.
#[derive(Clone, Copy)]
pub struct Lease {
    slot: usize,
    off: usize,
}

fn rt(what: &str, e: impl std::fmt::Display) -> Error {
    Error::Value(format!("CUDA {what}: {e}"))
}

fn sync_event(ev: usize) -> Result<()> {
    if ev == 0 {
        return Ok(());
    }
    // SAFETY: a live event of this context; waits only if the slot's last copy is still queued.
    unsafe { sys::cuEventSynchronize(ev as sys::CUevent) }
        .result()
        .map_err(|e| rt("cuEventSynchronize", e))
}

fn ready(ev: usize) -> Result<bool> {
    if ev == 0 {
        return Ok(true);
    }
    // SAFETY: a live event of this context.
    match unsafe { sys::cuEventQuery(ev as sys::CUevent) } {
        sys::CUresult::CUDA_SUCCESS => Ok(true),
        sys::CUresult::CUDA_ERROR_NOT_READY => Ok(false),
        e => Err(rt("cuEventQuery", format!("{e:?}"))),
    }
}

/// A free slot whose copies are done; else a new slot while the ring may grow; else the oldest
/// free slot after its copies finish (the host is `MAX_SLOTS` calls ahead of the stream).
fn pick(ring: &mut Ring) -> Result<usize> {
    let n = ring.slots.len();
    for k in 0..n {
        let i = (ring.next + k) % n;
        if !ring.slots[i].leased && ready(ring.slots[i].event)? {
            ring.next = (i + 1) % n;
            return Ok(i);
        }
    }
    if n < MAX_SLOTS {
        ring.slots.push(Slot::default());
        return Ok(n);
    }
    for k in 0..n {
        let i = (ring.next + k) % n;
        if !ring.slots[i].leased {
            sync_event(ring.slots[i].event)?;
            ring.next = (i + 1) % n;
            return Ok(i);
        }
    }
    Err(rt(
        "staging",
        format!("all {n} slots are held by live calls"),
    ))
}

/// Return a call's slot to its ring (its queued copies keep the event they recorded).
pub fn release(ctx: usize, stream: u64, lease: Option<Lease>) {
    let Some(l) = lease else { return };
    if let Ok(mut map) = rings().lock()
        && let Some(s) = map
            .get_mut(&(ctx, stream))
            .and_then(|r| r.slots.get_mut(l.slot))
    {
        s.leased = false;
    }
}

/// Copy `src` to device `dst` on `stream` through the call's pinned slot. Returns `false` (and
/// copies nothing) when no allocator is installed. The context `ctx` must be current.
pub fn upload(
    ctx: usize,
    stream: u64,
    lease: &mut Option<Lease>,
    dst: u64,
    src: &[u8],
) -> Result<bool> {
    let Some(alloc) = alloc().get() else {
        return Ok(false);
    };
    let mut map = rings().lock().map_err(|_| rt("staging", "poisoned"))?;
    let ring = map.entry((ctx, stream)).or_default();
    let l = match *lease {
        Some(l) => l,
        None => {
            let slot = pick(ring)?;
            let s = &mut ring.slots[slot];
            s.leased = true;
            s.retired.clear();
            Lease { slot, off: 0 }
        }
    };
    let s = &mut ring.slots[l.slot];
    let off = l.off.div_ceil(256) * 256;
    let need = off + src.len();
    if need > s.cap {
        // Earlier tables of this call are still queued from the old buffer: retire, never free.
        let cap = need.max(2 * s.cap).max(MIN_SLOT);
        let (host, keep) = alloc(cap)?;
        if off > 0 {
            // SAFETY: both buffers are live pinned host memory of at least `off` bytes.
            unsafe { std::ptr::copy_nonoverlapping(s.host as *const u8, host as *mut u8, off) };
        }
        if let Some(old) = s.keep.replace(keep) {
            s.retired.push(old);
        }
        (s.host, s.cap) = (host, cap);
    }
    if s.event == 0 {
        let mut ev: sys::CUevent = std::ptr::null_mut();
        // SAFETY: the caller holds `ctx` current.
        unsafe { sys::cuEventCreate(&mut ev, sys::CUevent_flags::CU_EVENT_DISABLE_TIMING as u32) }
            .result()
            .map_err(|e| rt("cuEventCreate", e))?;
        s.event = ev as usize;
    }
    let at = s.host + off as u64;
    // SAFETY: `at..at+len` lies inside the slot, which no queued copy reads (its lease is ours).
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), at as *mut u8, src.len()) };
    let cs = stream as usize as sys::CUstream;
    // SAFETY: pinned source, caller-vouched destination; both outlive the queued copy.
    unsafe { sys::cuMemcpyHtoDAsync_v2(dst, at as *const _, src.len(), cs) }
        .result()
        .map_err(|e| rt("cuMemcpyHtoDAsync", e))?;
    // SAFETY: live event and stream of the current context.
    unsafe { sys::cuEventRecord(s.event as sys::CUevent, cs) }
        .result()
        .map_err(|e| rt("cuEventRecord", e))?;
    *lease = Some(Lease {
        slot: l.slot,
        off: need,
    });
    Ok(true)
}
