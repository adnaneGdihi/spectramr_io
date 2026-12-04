//! The selected bytes of an `.npy` array into the caller's buffer. A file is read a run at a time
//! (`pread`). A deflated member is one forward pass: a selection whose runs leave storage order
//! visits them in storage order and writes each to its output place (`for_each_run_sorted`), so
//! it needs no run table and never restarts the decoder.
//!
//! Peak memory, for one selection: the output + the decoder's window and tables + a fixed skip
//! scratch. No term grows with the selection's run count.

use super::error::{Error, Result};
use super::npy::Data;
use super::select::{Dim, for_each_run, for_each_run_sorted};
use std::os::unix::fs::FileExt;

/// Writes the selection, returning the bytes written and the stored byte the last run ends at.
pub fn read_selection(
    data: &mut Data,
    key: &str,
    shape: &[usize],
    dims: &[Dim],
    size: usize,
    out: &mut [u8],
) -> Result<(usize, usize)> {
    let (mut at, mut stored_end, mut prev, mut in_order) = (0, 0, 0, true);
    for_each_run(shape, dims, |s, _| {
        in_order &= s >= prev;
        prev = s;
        Ok::<(), Error>(())
    })?;
    if let Data::Stream(st, base) = data
        && !in_order
    {
        let base = *base;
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
        match data {
            Data::File(f, base) => f.read_exact_at(dst, *base + (s * size) as u64)?,
            Data::Stream(st, base) => st.read_exact_at(*base + (s * size) as u64, dst, key)?,
        }
        at += n * size;
        stored_end = stored_end.max((s + n) * size);
        Ok::<(), Error>(())
    })?;
    Ok((at, stored_end))
}
