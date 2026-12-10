//! Narrow chunks copied together: chunks adjacent along the last axis whose runs are shorter than
//! a cache line (an M4Raw column chunk `(18, 4, 256, 1)` gives 8-byte runs) are copied as one
//! group, so each output row takes one contiguous write across the group instead of one strided
//! 8-byte write per chunk (a line fill per element). A group spans [`WIDE`] bytes of a row, within
//! [`GROUP_BYTES`], and a group of equal runs moves them at a constant size chosen once per call.
//! Every output byte comes from the same chunk byte as in the one-chunk copy
//! ([`super::hdf5_runs::copy_box`]); only the write order changes.

use super::hdf5::Result;
use super::hdf5_runs::{copy_box, rows};
use super::read_cache::Block;

/// A decoded chunk: the reader cache's block, or a buffer of the read's pool.
pub(super) enum Held {
    Cached(Block),
    Owned(Vec<u8>),
}

impl Held {
    pub(super) fn bytes(&self) -> &[u8] {
        match self {
            Held::Cached(b) => b.as_slice(),
            Held::Owned(v) => v,
        }
    }

    /// Returns an owned buffer to `pool` for the next chunk.
    pub(super) fn recycle(self, pool: &mut Vec<Vec<u8>>) {
        if let Held::Owned(v) = self {
            pool.push(v);
        }
    }
}

/// A waiting chunk: its bytes and `(src_o, dst_o, ext)`, its box in the chunk and the output.
pub(super) type Waiting = (Held, Vec<u64>, Vec<u64>, Vec<u64>);

/// Copies the waiting chunks into `out` (shape `count`) and empties `group` into `pool`.
pub(super) fn flush_group(
    group: &mut Vec<Waiting>,
    pool: &mut Vec<Vec<u8>>,
    out: &mut [u8],
    es: usize,
    dims: &[u64],
    count: &[u64],
) -> Result<()> {
    match group.as_slice() {
        [] => {}
        [(h, so, dof, ext)] => copy_box(h.bytes(), out, es, (dims, so), (count, dof), ext)?,
        [(_, so, dof, ext), ..] => {
            let last = dims.len() - 1;
            let parts: Vec<Part<'_>> = group
                .iter()
                .map(|(h, s, d, e)| Part {
                    src: h.bytes(),
                    src_at: s[last],
                    dst_at: d[last],
                    ext: e[last],
                })
                .collect();
            copy_group(&parts, out, es, dims, count, (so, dof, ext))?;
        }
    }
    group.drain(..).for_each(|(h, ..)| h.recycle(pool));
    Ok(())
}

/// Runs at least this many bytes long are copied a chunk at a time.
pub(super) const LINE: u64 = 64;
/// Row bytes a group aims to write per output row: wider rows cut the strided line and page
/// misses (M4Raw volume, 1 thread: 60 to 20 ms on gen9 against one line), wider still spills L2.
pub(super) const WIDE: u64 = 256;
/// Decoded bytes a group may hold beside the output.
pub(super) const GROUP_BYTES: usize = 4 << 20;

/// The chunks a group holds: `WIDE` bytes of runs, at most `GROUP_BYTES` of chunks, at least 1.
pub(super) fn group_len(run_bytes: u64, chunk_bytes: usize) -> usize {
    let by_row = WIDE.div_ceil(run_bytes.max(1)) as usize;
    by_row.min(GROUP_BYTES / chunk_bytes.max(1)).max(1)
}

/// One decoded chunk of a group: its bytes, and its box's start in the chunk and in the output
/// and its extent, along the last axis (the other axes are the group's first chunk's).
pub(super) struct Part<'a> {
    pub src: &'a [u8],
    pub src_at: u64,
    pub dst_at: u64,
    pub ext: u64,
}

#[inline(always)]
fn mv(dst: &mut [u8], src: &[u8], t: usize, s: usize, lb: usize) {
    match lb {
        8 => dst[t..t + 8].copy_from_slice(&src[s..s + 8]),
        16 => dst[t..t + 16].copy_from_slice(&src[s..s + 16]),
        4 => dst[t..t + 4].copy_from_slice(&src[s..s + 4]),
        _ => dst[t..t + lb].copy_from_slice(&src[s..s + lb]),
    }
}

/// Copies every part's box into `out` (shape `count`), elements of `es` bytes. The boxes share
/// every axis but the last with `(src_o, dst_o, ext)`, the first part's geometry in a chunk of
/// shape `dims`; each run lies along the last axis (the selection spans several chunks there).
pub(super) fn copy_group(
    parts: &[Part<'_>],
    out: &mut [u8],
    es: usize,
    dims: &[u64],
    count: &[u64],
    (src_o, dst_o, ext): (&[u64], &[u64], &[u64]),
) -> Result<()> {
    let n = dims.len();
    let (s0, t0) = (src_o[n - 1], dst_o[n - 1]);
    // One run length for the whole group lets the move be a constant size, decided once.
    let lb = parts[0].ext as usize * es;
    let uniform = parts.iter().all(|p| p.ext as usize * es == lb);
    rows(dims, src_o, count, dst_o, ext, |w| {
        let at = [w.s - s0, w.t - t0, w.rows, w.s_step, w.t_step].map(|x| x as usize);
        match (uniform, lb) {
            (true, 8) => fixed::<8>(parts, out, es, at),
            (true, 16) => fixed::<16>(parts, out, es, at),
            (true, 4) => fixed::<4>(parts, out, es, at),
            _ => {
                for i in 0..w.rows {
                    let (s, t) = (w.s + i * w.s_step - s0, w.t + i * w.t_step - t0);
                    for p in parts {
                        let (a, b) = ((s + p.src_at) as usize * es, (t + p.dst_at) as usize * es);
                        mv(out, p.src, b, a, p.ext as usize * es);
                    }
                }
            }
        }
        Ok(())
    })
}

/// The row loop of [`copy_group`] for parts whose runs are all `L` bytes: the same moves, each a
/// fixed-size copy.
#[inline(always)]
fn fixed<const L: usize>(parts: &[Part<'_>], out: &mut [u8], es: usize, at: [usize; 5]) {
    let [s, t, rows, ss, ts] = at;
    for i in 0..rows {
        let (s, t) = (s + i * ss, t + i * ts);
        for p in parts {
            let (a, b) = ((s + p.src_at as usize) * es, (t + p.dst_at as usize) * es);
            out[b..b + L].copy_from_slice(&p.src[a..a + L]);
        }
    }
}
