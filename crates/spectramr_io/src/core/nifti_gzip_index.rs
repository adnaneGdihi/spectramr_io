//! A random-access index of a single-member gzip stream (zran's scheme, on miniz_oxide): one pass
//! inflates the whole stream, checks its CRC and length, and every [`SPAN`] of output saves a
//! checkpoint — the decompressor state (bit buffer and Huffman tables included), the 32 KiB window
//! and the input offset. A later read of inflated bytes `[at, at + n)` resumes at the last
//! checkpoint at or before `at` and inflates at most `SPAN + n` bytes instead of `at + n`.
//!
//! The decompressor and the window are restored exactly, so the bytes are the stream's bytes
//! (`nifti_gzip_index_tests`). A read through the index checks no CRC: the build pass checked the
//! stream, and the index is only valid for the file identity it was built from (the caller keys it
//! by `FileId`). Memory: per checkpoint ~44 KiB (window + state), ~4% of the inflated size.
//! A multi-member stream (the native writer's parallel output) is not indexed: `build` is `None`.

use super::nifti::{Result, fmt_err};
use super::read_cache::{self, FileId, MemoKey};
use miniz_oxide::inflate::TINFLStatus;
use miniz_oxide::inflate::core::{DecompressorOxide, decompress, inflate_flags};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

/// Inflated bytes between checkpoints.
pub const SPAN: u64 = 1 << 20;
const WIN: usize = 32 << 10;
const READ: usize = 256 << 10;

/// A resumable inflate position: the decompressor, its circular window and both offsets.
#[derive(Clone)]
struct Cursor {
    state: Box<DecompressorOxide>,
    window: Box<[u8]>,
    /// File offset of the next compressed byte, and inflated bytes so far.
    inp: u64,
    out: u64,
}

pub struct GzIndex {
    points: Vec<Cursor>,
    /// Inflated length of the stream.
    pub len: u64,
    file_len: u64,
}

/// Offset of the deflate data after a gzip member header at the start of `h`; `None` if `h` is
/// not one or is too short to tell.
fn deflate_start(h: &[u8]) -> Option<usize> {
    if h.len() < 10 || h[..3] != [0x1f, 0x8b, 8] {
        return None;
    }
    let flg = h[3];
    let mut at = 10usize;
    if flg & 4 != 0 {
        let xlen = u16::from_le_bytes([*h.get(at)?, *h.get(at + 1)?]) as usize;
        at += 2 + xlen;
    }
    for bit in [8u8, 16] {
        if flg & bit != 0 {
            at += h.get(at..)?.iter().position(|&b| b == 0)? + 1;
        }
    }
    if flg & 2 != 0 {
        at += 2;
    }
    (at <= h.len()).then_some(at)
}

/// Inflates forward from `c`, handing each piece and its stream offset to `each`, which returns
/// false to stop after that piece; returns the status that ended the loop.
fn run(
    gz: &File,
    file_len: u64,
    c: &mut Cursor,
    mut each: impl FnMut(&Cursor, &[u8]) -> bool,
) -> Result<TINFLStatus> {
    let mut buf = vec![0u8; READ];
    let (mut lo, mut hi) = (0usize, 0usize);
    loop {
        if lo == hi {
            let want = READ.min(file_len.saturating_sub(c.inp) as usize);
            gz.read_exact_at(&mut buf[..want], c.inp)?;
            (lo, hi) = (0, want);
        }
        let more = c.inp + ((hi - lo) as u64) < file_len;
        let flags = if more {
            inflate_flags::TINFL_FLAG_HAS_MORE_INPUT
        } else {
            0
        };
        let pos = (c.out % WIN as u64) as usize;
        let (st, used, wrote) = decompress(&mut c.state, &buf[lo..hi], &mut c.window, pos, flags);
        lo += used;
        c.inp += used as u64;
        c.out += wrote as u64;
        let go = each(c, &c.window[pos..pos + wrote]);
        match st {
            TINFLStatus::Done => return Ok(st),
            TINFLStatus::NeedsMoreInput if !more && used == 0 && wrote == 0 => {
                return fmt_err(format!(
                    "gzip stream ends inside its data near inflated byte {}",
                    c.out
                ));
            }
            TINFLStatus::NeedsMoreInput | TINFLStatus::HasMoreOutput if go => {}
            TINFLStatus::NeedsMoreInput | TINFLStatus::HasMoreOutput => return Ok(st),
            s => {
                return fmt_err(format!(
                    "corrupt gzip stream near inflated byte {}: {s:?}",
                    c.out
                ));
            }
        }
    }
}

/// The index of `gz`, checkpointing every `span` inflated bytes, built in one pass that checks the
/// member's CRC and ISIZE. `None` for anything but a single-member gzip stream (zero padding after
/// the member is accepted). Corrupt data raises.
pub fn build(gz: &File, span: u64) -> Result<Option<GzIndex>> {
    let file_len = gz.metadata()?.len();
    let mut head = vec![0u8; (64 << 10).min(file_len as usize)];
    gz.read_exact_at(&mut head, 0)?;
    let Some(start) = deflate_start(&head) else {
        return Ok(None);
    };
    let mut c = Cursor {
        state: Box::default(),
        window: vec![0u8; WIN].into_boxed_slice(),
        inp: start as u64,
        out: 0,
    };
    let mut points = vec![c.clone()];
    let mut crc = 0u32;
    run(gz, file_len, &mut c, |at, piece| {
        // SAFETY: libdeflate reads the `piece.len()` bytes of `piece` and nothing else.
        crc = unsafe { libdeflate_sys::libdeflate_crc32(crc, piece.as_ptr().cast(), piece.len()) };
        if at.out - points.last().map_or(0, |q| q.out) >= span {
            points.push(at.clone());
        }
        true
    })?;
    let mut trailer = [0u8; 8];
    if c.inp + 8 > file_len {
        return fmt_err("gzip stream ends inside its trailer");
    }
    gz.read_exact_at(&mut trailer, c.inp)?;
    let (want_crc, want_len) = (
        u32::from_le_bytes(trailer[..4].try_into().expect("4 bytes")),
        u32::from_le_bytes(trailer[4..].try_into().expect("4 bytes")),
    );
    if want_crc != crc || u64::from(want_len) != c.out % (1 << 32) {
        return fmt_err("gzip member CRC or length does not match its data");
    }
    // Only zero padding may follow; another member means a multi-member stream.
    let rest = file_len - (c.inp + 8);
    let mut tail = vec![0u8; rest.min(64 << 10) as usize];
    gz.read_exact_at(&mut tail, c.inp + 8)?;
    if tail.iter().any(|&b| b != 0) || rest > tail.len() as u64 {
        return Ok(None);
    }
    Ok(Some(GzIndex {
        points,
        len: c.out,
        file_len,
    }))
}

/// Inflated bytes `[at, at + out.len())` of the stream through `idx`; returns how many were
/// written (short only past the stream's end).
pub fn read_at(gz: &File, idx: &GzIndex, at: u64, out: &mut [u8]) -> Result<usize> {
    let k = idx
        .points
        .partition_point(|p| p.out <= at)
        .saturating_sub(1);
    let mut c = idx.points[k].clone();
    let (end, mut got) = (at + out.len() as u64, 0usize);
    if out.is_empty() || at >= idx.len {
        return Ok(0);
    }
    run(gz, idx.file_len, &mut c, |cur, piece| {
        let lo = cur.out - piece.len() as u64;
        let (a, b) = (at.max(lo), end.min(cur.out));
        if a < b {
            let src = &piece[(a - lo) as usize..(b - lo) as usize];
            out[(a - at) as usize..(b - at) as usize].copy_from_slice(src);
            got = got.max((b - at) as usize);
        }
        cur.out < end
    })?;
    Ok(got)
}

/// The index of `gz` from the reader memo, built on first use (one full pass). `None` when the
/// memo is off (an index nobody keeps would cost a full pass per read), the stream is not a
/// single gzip member, or the build pass fails (truncated or corrupt): the streaming path then
/// reads it and raises, or not, exactly as without an index. Not indexable is memoised as such.
pub fn memoised(gz: &File) -> Result<Option<Arc<GzIndex>>> {
    if read_cache::memo_budget() == 0 {
        return Ok(None);
    }
    let points = super::nifti_data::gz_isize(gz)? as u64 / SPAN + 1;
    // Per checkpoint: the window, the decompressor state and the cursor.
    let cost = points as usize * (WIN + std::mem::size_of::<DecompressorOxide>() + 64);
    let idx: Arc<Option<Arc<GzIndex>>> =
        read_cache::memo(MemoKey::GzIndex(FileId::of(gz)?), cost, || {
            Ok(build(gz, SPAN).ok().flatten().map(Arc::new))
        })?;
    Ok((*idx).clone())
}

#[cfg(test)]
#[path = "nifti_gzip_index_tests.rs"]
mod tests;

/// A part of the volume from the nearest checkpoint of the memoised index, whose build pass
/// checked the stream's CRC: the bytes read, or `None` for a whole volume (`whole`, streamed as
/// before) or a stream with no index.
pub fn read_part(gz: &File, whole: bool, at: u64, out: &mut [u8]) -> Result<Option<usize>> {
    if whole {
        return Ok(None);
    }
    match memoised(gz)? {
        Some(idx) => read_at(gz, &idx, at, out).map(Some),
        None => Ok(None),
    }
}
