//! Chunk decoding for the HDF5 reader: pread, libdeflate inflate and a blocked unshuffle,
//! the last stage writing straight into the destination. Filters other than deflate and
//! shuffle raise. `shuffle`, the forward filter, is the writer's.

use super::hdf5::Result;
use super::hdf5::{Error, Plan};
use super::limits::inflate_bound;
use super::uninit::read_exact_at_par;
use hdf5_reader::chunk_index::ChunkEntry;
use std::cell::RefCell;
use std::fs::File;
use std::os::unix::fs::FileExt;

use hdf5_reader::messages::filter_pipeline::{FILTER_DEFLATE, FILTER_SHUFFLE};

// `UN`: planes -> interleaved elements (read); otherwise interleaved -> planes (write).
fn shuffle_n<const E: usize, const UN: bool>(src: &[u8], dst: &mut [u8], n: usize) {
    const B: usize = 32;
    let blocks = n / B;
    for blk in 0..blocks {
        let mut tile = [[0u8; E]; B];
        let elems = blk * B * E..(blk + 1) * B * E;
        if UN {
            for b in 0..E {
                let plane = &src[b * n + blk * B..b * n + blk * B + B];
                for j in 0..B {
                    tile[j][b] = plane[j];
                }
            }
            dst[elems].copy_from_slice(tile.as_flattened());
        } else {
            tile.as_flattened_mut().copy_from_slice(&src[elems]);
            for b in 0..E {
                let plane = &mut dst[b * n + blk * B..b * n + blk * B + B];
                for j in 0..B {
                    plane[j] = tile[j][b];
                }
            }
        }
    }
    for i in blocks * B..n {
        for b in 0..E {
            match UN {
                true => dst[i * E + b] = src[b * n + i],
                false => dst[b * n + i] = src[i * E + b],
            }
        }
    }
}

fn shuffle_any<const UN: bool>(src: &[u8], dst: &mut [u8], es: usize) {
    let n = if es > 1 { src.len() / es } else { 0 };
    match es {
        2 => shuffle_n::<2, UN>(src, dst, n),
        4 => shuffle_n::<4, UN>(src, dst, n),
        8 => shuffle_n::<8, UN>(src, dst, n),
        16 => shuffle_n::<16, UN>(src, dst, n),
        _ => (0..n * es).for_each(|o| {
            let p = (o % es) * n + o / es;
            match UN {
                true => dst[o] = src[p],
                false => dst[p] = src[o],
            }
        }),
    }
    dst[n * es..].copy_from_slice(&src[n * es..]);
}

/// Inverse of the HDF5 byte shuffle; trailing bytes past the last whole element are not shuffled.
pub fn unshuffle(src: &[u8], dst: &mut [u8], es: usize) {
    let n = if es > 1 { src.len() / es } else { 0 };
    let done = super::hdf5_unshuffle::blocks(src, dst, es, n);
    if done == 0 {
        return shuffle_any::<true>(src, dst, es);
    }
    for i in done..n {
        for b in 0..es {
            dst[i * es + b] = src[b * n + i];
        }
    }
    dst[n * es..].copy_from_slice(&src[n * es..]);
}

/// The HDF5 byte shuffle (H5Z_FILTER_SHUFFLE): byte `b` of every element into plane `b`.
pub fn shuffle(src: &[u8], dst: &mut [u8], es: usize) {
    shuffle_any::<false>(src, dst, es)
}

struct Scratch {
    a: Vec<u8>,
    b: Vec<u8>,
    inflate: libdeflater::Decompressor,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::new(Scratch {
        a: Vec::new(), b: Vec::new(), inflate: libdeflater::Decompressor::new(),
    });
}

/// Scratch capacity a thread always keeps.
const KEEP: usize = 4 << 20;

/// Free `v` when it is far larger than the chunk just decoded needed: one outsized chunk must
/// not pin its size in every worker for the life of the process. A steady stream of equal
/// chunks keeps its buffer, so there is no allocation per chunk.
fn release_outlier(v: &mut Vec<u8>, used: usize) {
    if v.capacity() > KEEP.max(used.saturating_mul(4)) {
        *v = Vec::new();
    }
}

fn stage(
    id: u16,
    cd: &[u32],
    es: usize,
    inflate: &mut libdeflater::Decompressor,
    src: &[u8],
    dst: &mut [u8],
) -> Result<()> {
    match id {
        FILTER_DEFLATE => match inflate.zlib_decompress(src, dst) {
            Ok(n) if n == dst.len() => Ok(()),
            Ok(n) => Err(Error::Io(format!(
                "chunk inflates to {n} bytes, expected {}",
                dst.len()
            ))),
            Err(e) => Err(Error::Io(format!("corrupt deflate chunk: {e}"))),
        },
        FILTER_SHUFFLE if src.len() == dst.len() => {
            unshuffle(src, dst, cd.first().map_or(es, |&v| v as usize).max(1));
            Ok(())
        }
        FILTER_SHUFFLE => Err(Error::Io("shuffle stage length mismatch".into())),
        _ => Err(Error::Unsupported(format!(
            "HDF5 filter id {id} (deflate and shuffle only)"
        ))),
    }
}

/// Refuse a chunk whose decoded size the file cannot back, before a buffer of that size exists:
/// an unfiltered chunk is `want` file bytes, a filtered one inflates at most 1032:1.
pub fn chunk_fits(
    file_len: u64,
    filtered: bool,
    address: u64,
    stored: u64,
    want: usize,
) -> Result<()> {
    let want = want as u64;
    let fits = if filtered {
        want <= inflate_bound(stored)
    } else {
        address.checked_add(want).is_some_and(|end| end <= file_len)
    };
    if fits {
        return Ok(());
    }
    Err(Error::Io(format!(
        "chunk at {address} declares {want} decoded bytes, more than its {} bytes in a file of \
         {file_len} can hold",
        if filtered {
            stored
        } else {
            file_len.saturating_sub(address)
        }
    )))
}

/// The chunk at `e`, every active filter undone, written into `dst` (one whole chunk of bytes).
pub fn decode_chunk(
    file: &File,
    file_len: u64,
    plan: &Plan,
    e: &ChunkEntry,
    dst: &mut [u8],
) -> Result<()> {
    // Indexes of unfiltered datasets may store no chunk size; the chunk is then exactly `dst`.
    let size = if plan.filters.is_empty() {
        dst.len() as u64
    } else {
        e.size
    };
    if e.address.checked_add(size).is_none_or(|end| end > file_len) {
        return Err(Error::Io(format!(
            "chunk at {} of {size} bytes lies past EOF {file_len}",
            e.address
        )));
    }
    let active: Vec<_> = plan
        .filters
        .iter()
        .enumerate()
        .filter(|(i, _)| *i >= 32 || e.filter_mask & (1 << i) == 0)
        .map(|(_, f)| f)
        .collect();
    let io = |r: std::io::Result<()>| r.map_err(|x| Error::Io(format!("chunk read: {x}")));
    if active.is_empty() {
        if size != dst.len() as u64 {
            return Err(Error::Io(format!(
                "unfiltered chunk holds {size} bytes, expected {}",
                dst.len()
            )));
        }
        return io(read_exact_at_par(file, dst, e.address));
    }
    SCRATCH.with(|cell| {
        let s = &mut *cell.borrow_mut();
        let (mut cur, mut spare) = (std::mem::take(&mut s.a), std::mem::take(&mut s.b));
        cur.resize(size as usize, 0);
        let mut r = io(file.read_exact_at(&mut cur, e.address));
        for (i, (id, cd)) in active.iter().rev().enumerate() {
            if r.is_err() {
                break;
            }
            if i + 1 == active.len() {
                r = stage(*id, cd, plan.elem.size(), &mut s.inflate, &cur, dst);
            } else {
                spare.resize(dst.len(), 0);
                r = stage(*id, cd, plan.elem.size(), &mut s.inflate, &cur, &mut spare);
                std::mem::swap(&mut cur, &mut spare);
            }
        }
        let used = (size as usize).max(dst.len());
        release_outlier(&mut cur, used);
        release_outlier(&mut spare, used);
        (s.a, s.b) = (cur, spare);
        r
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scratch_is_kept_for_equal_chunks_and_freed_after_an_outlier() {
        let mut v = vec![0u8; 64 << 20];
        release_outlier(&mut v, 64 << 20); // the chunk that needed it
        assert_eq!(v.capacity(), 64 << 20);
        release_outlier(&mut v, 20 << 20); // within 4x: kept, no churn
        assert_eq!(v.capacity(), 64 << 20);
        release_outlier(&mut v, 1 << 20); // 64x the need: freed
        assert_eq!(v.capacity(), 0);
        let mut small = vec![0u8; KEEP];
        release_outlier(&mut small, 16); // under the floor: kept
        assert_eq!(small.capacity(), KEEP);
    }
}
