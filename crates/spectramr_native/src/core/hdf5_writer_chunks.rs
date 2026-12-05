//! Chunked storage for the HDF5 writer: h5py's chunk-shape guess, each chunk gathered from the
//! strided view (edge chunks zero-padded to the full chunk, as libhdf5 stores them), shuffled
//! and zlib-deflated `threads` chunks at a time, then indexed by a version-1 B-tree.
//!
//! Peak memory: `threads` chunks in and out, plus one B-tree key per chunk.

use super::error::{Error, Result};
use super::hdf5_filters::shuffle;
use super::hdf5_writer_meta::UNDEF;
use super::scoped_par;
use super::shape::{numel, unravel};
use super::strided::View;
use libdeflater::{CompressionLvl, Compressor};
use std::io::Write;

const CHUNK_BASE: f64 = 16.0 * 1024.0;
const CHUNK_MIN: f64 = 8.0 * 1024.0;
const CHUNK_MAX: f64 = 1024.0 * 1024.0;
/// libhdf5's default chunk B-tree rank (`HDF5_BTREE_CHUNK_IK_DEF`): 2K children per node, and
/// every node is read at that full size.
const BTREE_K: usize = 32;

/// `h5py._hl.filters.guess_chunk(shape, None, item)`.
pub fn guess_chunk(shape: &[usize], item: usize) -> Result<Vec<usize>> {
    if shape.is_empty() {
        return Err(Error::Value(
            "Chunks not allowed for scalar datasets.".into(),
        ));
    }
    let mut chunks: Vec<f64> = shape
        .iter()
        .map(|&n| if n == 0 { 1024.0 } else { n as f64 })
        .collect();
    let prod = |c: &[f64]| c.iter().product::<f64>();
    let dset = prod(&chunks) * item as f64;
    let target =
        (CHUNK_BASE * 2f64.powf((dset / (1024.0 * 1024.0)).log10())).clamp(CHUNK_MIN, CHUNK_MAX);
    let mut idx = 0;
    loop {
        let bytes = prod(&chunks) * item as f64;
        let near = (bytes - target).abs() / target < 0.5;
        if (bytes < target || near) && bytes < CHUNK_MAX || prod(&chunks) == 1.0 {
            break;
        }
        let k = idx % chunks.len();
        chunks[k] = (chunks[k] / 2.0).ceil();
        idx += 1;
    }
    Ok(chunks.into_iter().map(|c| c as usize).collect())
}

/// What each chunk goes through before it is written.
#[derive(Clone, Copy)]
pub struct Filters {
    pub shuffle: bool,
    /// zlib level 0..=9.
    pub deflate: Option<u32>,
}

/// One written chunk: its element offset, file address and stored size.
pub struct Entry {
    offset: Vec<u64>,
    addr: u64,
    size: u32,
}

fn encode(view: &View, grid: &[usize], chunks: &[usize], f: Filters, at: usize) -> Result<Vec<u8>> {
    let item = view.item();
    let start: Vec<usize> = unravel(at, grid)
        .iter()
        .zip(chunks)
        .map(|(g, c)| g * c)
        .collect();
    let block = view.block(&start, chunks)?;
    let mut raw = vec![0u8; numel(chunks, item)? * item];
    block.gather_padded(&mut raw, chunks);
    if f.shuffle && item > 1 {
        let mut s = vec![0u8; raw.len()];
        shuffle(&raw, &mut s, item);
        raw = s;
    }
    let Some(level) = f.deflate else {
        return Ok(raw);
    };
    let lvl = CompressionLvl::new(level as i32)
        .map_err(|_| Error::Value(format!("deflate level {level} is not 0..=9")))?;
    let mut c = Compressor::new(lvl);
    let mut out = vec![0u8; c.zlib_compress_bound(raw.len())];
    let n = c
        .zlib_compress(&raw, &mut out)
        .map_err(|e| Error::Value(format!("chunk deflate failed: {e}")))?;
    out.truncate(n);
    Ok(out)
}

/// Write every chunk of `view` in C order of the chunk grid from file position `*pos`.
pub fn write_chunks(
    out: &mut impl Write,
    pos: &mut u64,
    view: &View,
    chunks: &[usize],
    f: Filters,
    threads: usize,
) -> Result<Vec<Entry>> {
    let grid: Vec<usize> = view
        .shape()
        .iter()
        .zip(chunks)
        .map(|(n, c)| n.div_ceil(*c))
        .collect();
    let total = numel(&grid, 1)?;
    let mut entries = Vec::with_capacity(total);
    let mut next = 0;
    while next < total {
        let batch: Vec<usize> = (next..total.min(next + threads.max(1))).collect();
        let parts = scoped_par::try_map(&batch, |&at| encode(view, &grid, chunks, f, at))?;
        for (at, p) in batch.iter().zip(parts) {
            let size = u32::try_from(p.len())
                .map_err(|_| Error::Value("a stored chunk exceeds 4 GiB".into()))?;
            out.write_all(&p)
                .map_err(|e| Error::Io(format!("writing a chunk: {e}")))?;
            let offset = unravel(*at, &grid)
                .iter()
                .zip(chunks)
                .map(|(g, c)| (g * c) as u64)
                .collect();
            entries.push(Entry {
                offset,
                addr: *pos,
                size,
            });
            *pos += p.len() as u64;
        }
        next += batch.len();
    }
    Ok(entries)
}

fn key(k: &mut Vec<u8>, size: u32, offset: &[u64]) {
    k.extend(size.to_le_bytes());
    k.extend(0u32.to_le_bytes());
    for &o in offset.iter().chain([&0]) {
        k.extend(o.to_le_bytes());
    }
}

/// One node: `children` (left key, address) and its right key, padded to the full 2K-entry
/// size libhdf5 reads.
fn node(level: u8, children: &[(Vec<u8>, u64)], right: &[u8]) -> Vec<u8> {
    let ksize = right.len();
    let mut n = b"TREE".to_vec();
    n.extend([1u8, level]);
    n.extend((children.len() as u16).to_le_bytes());
    n.extend(UNDEF.to_le_bytes());
    n.extend(UNDEF.to_le_bytes());
    for (k, addr) in children {
        n.extend(k);
        n.extend(addr.to_le_bytes());
    }
    n.extend(right);
    n.resize(24 + 2 * BTREE_K * 8 + (2 * BTREE_K + 1) * ksize, 0);
    n
}

/// Write the B-tree indexing `entries` from `*pos`; the root address, `UNDEF` when empty.
pub fn write_btree(
    out: &mut impl Write,
    pos: &mut u64,
    entries: &[Entry],
    chunks: &[usize],
) -> Result<u64> {
    let Some(last) = entries.last() else {
        return Ok(UNDEF);
    };
    let mut right = Vec::new();
    let past: Vec<u64> = last
        .offset
        .iter()
        .zip(chunks)
        .map(|(o, c)| o + *c as u64)
        .collect();
    key(&mut right, 0, &past);
    let mut level: Vec<(Vec<u8>, u64)> = entries
        .iter()
        .map(|e| {
            let mut k = Vec::new();
            key(&mut k, e.size, &e.offset);
            (k, e.addr)
        })
        .collect();
    for depth in 0u8.. {
        let mut up = Vec::new();
        let groups: Vec<_> = level.chunks(2 * BTREE_K).collect();
        for (g, group) in groups.iter().enumerate() {
            // A node's right key is the next node's left key; the last one bounds the dataset.
            let r = groups.get(g + 1).map_or(&right, |n| &n[0].0);
            let bytes = node(depth, group, r);
            out.write_all(&bytes)
                .map_err(|e| Error::Io(format!("writing a B-tree node: {e}")))?;
            up.push((group[0].0.clone(), *pos));
            *pos += bytes.len() as u64;
        }
        if up.len() == 1 {
            return Ok(up[0].1);
        }
        level = up;
    }
    unreachable!("a level always halves the node count")
}
