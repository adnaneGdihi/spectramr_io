//! The selected bytes of an `.npy` array into the caller's buffer. A file is read a run at a time
//! (`pread`), short runs close together through one window (`npy_group.rs`), straight into the
//! output without a zero fill. A deflated member is one forward pass: a selection whose runs leave
//! storage order visits them in storage order and writes each to its output place
//! (`for_each_run_sorted`), so it needs no run table and never restarts the decoder; its output
//! is zero-filled first because the decoder works on initialised bytes.
//!
//! Peak memory, for one selection: the output + the decoder's window and tables + a fixed skip
//! scratch. No term grows with the selection's run count.

use super::error::{Error, Result};
use super::npy::Data;
use super::npy_group::{Group, SMALL_RUN, WINDOW};
use super::select::{Dim, for_each_run, for_each_run_sorted};
use super::select_lines::Lines;
use super::uninit;
use std::fs::File;
use std::mem::MaybeUninit;

/// Writes the selection, returning the bytes written and the stored byte the last run ends at.
pub fn read_selection(
    data: &mut Data,
    key: &str,
    shape: &[usize],
    dims: &[Dim],
    size: usize,
    out: &mut [MaybeUninit<u8>],
) -> Result<(usize, usize)> {
    let (mut at, mut stored_end) = (0, 0);
    if let Data::Stream(st, base) = data {
        out.fill(MaybeUninit::new(0));
        // SAFETY: the fill above initialised every byte.
        let out = unsafe { uninit::assume_init(out) };
        let (mut prev, mut in_order) = (0, true);
        for_each_run(shape, dims, |s, _| {
            in_order &= s >= prev;
            prev = s;
            Ok::<(), Error>(())
        })?;
        let base = *base;
        if !in_order {
            for_each_run_sorted(shape, dims, |s, o, n| {
                let (dst, len) = (&mut out[o * size..(o + n) * size], n * size);
                st.read_exact_at(base + (s * size) as u64, dst, key)?;
                at += len;
                stored_end = stored_end.max((s + n) * size);
                Ok::<(), Error>(())
            })?;
            return Ok((at, stored_end));
        }
        for_each_run(shape, dims, |s, n| {
            let dst = &mut out[at..at + n * size];
            st.read_exact_at(base + (s * size) as u64, dst, key)?;
            at += n * size;
            stored_end = stored_end.max((s + n) * size);
            Ok::<(), Error>(())
        })?;
        return Ok((at, stored_end));
    }
    let Data::File(f, base) = data else {
        unreachable!("a stream was handled above")
    };
    read_file_runs(f, *base, shape, dims, size, out)
}

/// The selection of the raw C-ordered array of `shape` at byte `base` of `f` into `out`, reading
/// only its runs (and the gaps between short neighbours, `npy_group.rs`); returns as
/// [`read_selection`]. Shared by the `.npy` reader and the raw volume bodies (`body.rs`).
pub fn read_file_runs(
    f: &File,
    base: u64,
    shape: &[usize],
    dims: &[Dim],
    size: usize,
    out: &mut [MaybeUninit<u8>],
) -> Result<(usize, usize)> {
    let (mut at, mut stored_end) = (0, 0);
    let mut group = Group::default();
    let lines = Lines::of(shape, dims, size, WINDOW, SMALL_RUN);
    let lines = lines.as_ref();
    if lines.is_some() {
        out.fill(MaybeUninit::new(0));
    }
    let (shape, dims, size) = lines.map_or((shape, dims, size), |l| (&l.shape, &l.dims, l.item));
    for_each_run(shape, dims, |s, n| {
        // Adjacent whole lines arrive as one run.
        let each = lines.map_or(n, |l| l.span);
        for s in (s..s + n).step_by(each) {
            let (lo, len) = (s * size, each * size);
            if !group.takes(lo, len) {
                group.flush(f, base, lines, out)?;
            }
            group.push(lo, len, at);
            at += lines.map_or(len, |l| l.put);
            stored_end = stored_end.max(lo + len);
        }
        Ok::<(), Error>(())
    })?;
    group.flush(f, base, lines, out)?;
    Ok((at, stored_end))
}
