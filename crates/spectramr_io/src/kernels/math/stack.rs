//! `torch.stack(items)`: N equal-shape arrays into one `(N, *shape)` destination, the collate
//! primitive. The destination is any caller-owned buffer (a pinned torch tensor's memory).
//!
//! Parallel over items in fixed order: thread `k` copies a contiguous run of whole items into
//! its own window of `dst`, so the bytes do not depend on the thread count. A single item, or a
//! batch under `scoped_par::PAR_MIN_BYTES`, runs inline. Peak memory: the output only.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;

/// What a stack is over, which decides `stackable`'s wording and error kind.
#[derive(Clone, Copy, Debug)]
pub enum Stacked {
    /// torch tensors: `torch.stack`'s RuntimeError messages.
    Tensors,
    /// numpy arrays: the same messages as a ValueError.
    Arrays,
}

/// The one check before any stack: every entry has entry 0's dtype (by name; empty when the
/// caller checked them against its destination) and shape, dtype first as `torch.stack` checks.
pub fn stackable<S: AsRef<[usize]>>(what: Stacked, dtypes: &[&str], shapes: &[S]) -> Result<()> {
    let (noun, fail): (&str, fn(String) -> Error) = match what {
        Stacked::Tensors => ("tensor", Error::Runtime),
        Stacked::Arrays => ("array", Error::Value),
    };
    let Some(first) = shapes.first().map(AsRef::as_ref) else {
        return Err(fail(format!("stack expects a non-empty list of {noun}s")));
    };
    if let Some(k) = dtypes.iter().position(|d| *d != dtypes[0]) {
        return Err(fail(format!(
            "stack expects each {noun} to have the same dtype, but got {} at entry 0 and {} at \
             entry {k}",
            dtypes[0], dtypes[k]
        )));
    }
    if let Some(k) = shapes.iter().position(|s| s.as_ref() != first) {
        return Err(fail(format!(
            "stack expects each {noun} to be equal size, but got {first:?} at entry 0 and {:?} \
             at entry {k}",
            shapes[k].as_ref()
        )));
    }
    Ok(())
}

pub fn stack_threads<T: Copy + Send + Sync>(
    items: &[&[T]],
    dst: &mut [T],
    threads: usize,
) -> Result<()> {
    stack_pieces(items, dst, threads, usize::MAX, |src, out| {
        out.copy_from_slice(src)
    })
}

/// The bytes of an item observed and copied as one piece: small enough that the copy reads the
/// piece `observe` just loaded from the core's own cache (256 KiB L2 on the cluster CPUs).
const PIECE: usize = 64 << 10;

/// From this item size on the pieces are written with non-temporal stores, as the one `memcpy`
/// of the plain stack writes an item this large.
const STREAM_MIN: usize = 4 << 20;

/// [`stack_threads`] that shows `observe` each piece of the items just before it is copied, so a
/// check adds no second pass over memory. Every piece is shown once, whole 64 KiB apart from an
/// item's last.
pub fn stack_observed(
    items: &[&[u8]],
    dst: &mut [u8],
    threads: usize,
    observe: impl Fn(&[u8]) + Sync,
) -> Result<()> {
    let streamed = items.first().is_some_and(|it| it.len() >= STREAM_MIN);
    stack_pieces(items, dst, threads, PIECE, |src, out| {
        observe(src);
        if streamed {
            copy_streamed(src, out);
        } else {
            out.copy_from_slice(src);
        }
    })
}

/// [`stack_threads`] with the copy handed to `place(src, out)` in pieces of at most `piece`
/// elements of an item, in order. `place` must leave `out` equal to `src`.
fn stack_pieces<T: Copy + Send + Sync>(
    items: &[&[T]],
    dst: &mut [T],
    threads: usize,
    piece: usize,
    place: impl Fn(&[T], &mut [T]) + Sync,
) -> Result<()> {
    let Some(first) = items.first() else {
        return Err(Error::Value(
            "stack expects a non-empty list of arrays".into(),
        ));
    };
    let len = first.len();
    if let Some((k, it)) = items.iter().enumerate().find(|(_, it)| it.len() != len) {
        return Err(Error::Value(format!(
            "stack expects each array to be equal size, but item 0 has {len} elements and item {k} \
             has {}",
            it.len()
        )));
    }
    let total = len
        .checked_mul(items.len())
        .ok_or_else(|| Error::Value("stacked size overflows".into()))?;
    if dst.len() != total {
        return Err(Error::Value(format!(
            "output holds {} elements, {} items of {len} need {total}",
            dst.len(),
            items.len()
        )));
    }
    if len == 0 {
        return Ok(());
    }
    let t = scoped_par::threads_for(std::mem::size_of_val(dst), threads);
    scoped_par::try_for_each_run(dst, len, t, |first, run| -> Result<()> {
        for (k, slot) in run.chunks_exact_mut(len).enumerate() {
            let item = items[first + k];
            for (src, out) in item.chunks(piece).zip(slot.chunks_mut(piece)) {
                place(src, out);
            }
        }
        Ok(())
    })
}

/// `torch.cat` of items viewed as `(outer, len_k)` rows: row `o` of `dst` is row `o` of every
/// item in turn (`outer = 1` concatenates flat). Inline; the graph collate's node and edge lists.
pub fn concat_rows<T: Copy>(items: &[&[T]], outer: usize, dst: &mut [T]) -> Result<()> {
    if outer == 0 || items.iter().any(|it| !it.len().is_multiple_of(outer)) {
        return Err(Error::Value(format!(
            "items of {:?} elements are not {outer} rows each",
            items.iter().map(|it| it.len()).collect::<Vec<_>>()
        )));
    }
    let total: usize = items.iter().map(|it| it.len()).sum();
    if dst.len() != total {
        return Err(Error::Value(format!(
            "output holds {} elements, the items {total}",
            dst.len()
        )));
    }
    let mut at = 0;
    for o in 0..outer {
        for it in items {
            let w = it.len() / outer;
            dst[at..at + w].copy_from_slice(&it[o * w..(o + 1) * w]);
            at += w;
        }
    }
    Ok(())
}

pub fn stack_into<T: Copy + Send + Sync>(items: &[&[T]], dst: &mut [T]) -> Result<()> {
    let t = scoped_par::threads()?;
    stack_threads(items, dst, t)
}

/// `dst = src` with non-temporal stores: the destination bypasses the cache, as `memcpy` does for
/// a large copy, so a copy made piece by piece keeps that for a large item. Equal lengths.
#[cfg(target_arch = "x86_64")]
fn copy_streamed(src: &[u8], dst: &mut [u8]) {
    use std::arch::x86_64::{__m128i, _mm_loadu_si128, _mm_sfence, _mm_stream_si128};
    assert_eq!(src.len(), dst.len());
    let head = dst.as_ptr().align_offset(16).min(dst.len());
    dst[..head].copy_from_slice(&src[..head]);
    let (vs, tail) = src[head..].as_chunks::<16>();
    let (os, rest) = dst[head..].as_chunks_mut::<16>();
    for (v, o) in vs.iter().zip(os) {
        // SAFETY: `o` is 16 writable bytes at a 16-byte aligned address (`head`); `v` is 16
        // readable bytes, loaded unaligned. SSE2 is baseline x86_64.
        unsafe {
            _mm_stream_si128(
                o.as_mut_ptr().cast::<__m128i>(),
                _mm_loadu_si128(v.as_ptr().cast()),
            );
        }
    }
    // SAFETY: orders the streamed stores before any later load of `dst`, on any thread.
    unsafe { _mm_sfence() };
    rest.copy_from_slice(tail);
}

#[cfg(not(target_arch = "x86_64"))]
fn copy_streamed(src: &[u8], dst: &mut [u8]) {
    dst.copy_from_slice(src);
}
