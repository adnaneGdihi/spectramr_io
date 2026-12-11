//! The raw-data half of the HDF5 reader: a box selection read straight into the caller's bytes.
//! Contiguous data is one pread per contiguous run; a chunk is pread, inflated by libdeflate,
//! unshuffled, and decoded directly into the output when the selection covers it whole.
//! With the reader cache on, a filtered chunk the selection uses partly is decoded once into
//! `read_cache` and copied from there on later reads. A chunk used whole never touches the cache:
//! a lookup gained under 2x on a full read (native/profile/read_cache.py), so it was dropped.
//! Partial chunks whose runs along the last axis are under a cache line are copied in groups
//! (`hdf5_group`); peak memory adds one group of decoded chunks, at most `GROUP_BYTES`.

use super::hdf5::{Error, Layout, Plan, Result};
use super::hdf5_filters::{chunk_fits, decode_chunk};
use super::hdf5_group::{Held, LINE, Waiting, flush_group, group_len};
use super::hdf5_runs::{copy_box, run_axis, runs, strides};
use super::limits::try_zeroed;
use super::read_cache::{self, BlockKey, FileId};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

/// One axis of a selection: `count` elements from `start`, unit stride.
#[derive(Clone, Copy, Debug)]
pub struct Dim {
    pub start: u64,
    pub count: u64,
}

/// The value of storage that was never written, or a refusal when the file defines none.
fn unwritten(plan: &Plan) -> Result<&[u8]> {
    plan.fill.as_deref().ok_or_else(|| {
        Error::Unsupported(format!(
            "{}: the selection covers unwritten storage of a dataset with fill_time=never, which has no defined value",
            plan.name
        ))
    })
}

fn fill(out: &mut [u8], pattern: &[u8]) {
    for c in out.chunks_exact_mut(pattern.len()) {
        c.copy_from_slice(pattern);
    }
}

/// Refuses a compact or written contiguous dataset whose stored bytes cannot hold its declared
/// shape; `Hdf5Source::open` calls it so the refusal comes before any output is allocated.
pub fn check_stored(file: &File, plan: &Plan) -> Result<()> {
    let total = plan
        .shape
        .iter()
        .try_fold(plan.elem.size() as u64, |acc, &n| acc.checked_mul(n))
        .ok_or_else(|| Error::Io(format!("{}: extent {:?} overflows", plan.name, plan.shape)))?;
    match &plan.layout {
        Layout::Compact(data) if (data.len() as u64) < total => Err(Error::Io(format!(
            "compact data holds {} bytes, expected {total}",
            data.len()
        ))),
        Layout::Contiguous(Some(at), size) => {
            let file_len = file.metadata().map_err(|e| Error::Io(e.to_string()))?.len();
            if *size < total || at.checked_add(total).is_none_or(|end| end > file_len) {
                return Err(Error::Io(format!(
                    "contiguous data of {size} bytes at {at} cannot hold {total} (file {file_len})"
                )));
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

/// Reads the box `sel` of `plan`'s dataset into `out`, which holds exactly that box, C-ordered.
/// `id` is `file`'s identity, the key its decoded chunks are cached under.
pub fn read(file: &File, id: FileId, plan: &Plan, sel: &[Dim], out: &mut [u8]) -> Result<()> {
    let shape = &plan.shape;
    let es = plan.elem.size() as u64;
    if sel.len() != shape.len() {
        return Err(Error::Index(format!(
            "selection has {} axes, dataset {}",
            sel.len(),
            shape.len()
        )));
    }
    for (k, (d, &n)) in sel.iter().zip(shape).enumerate() {
        if d.start.checked_add(d.count).is_none_or(|end| end > n) {
            return Err(Error::Index(format!(
                "axis {k}: {}+{} outside size {n}",
                d.start, d.count
            )));
        }
    }
    let (start, count): (Vec<u64>, Vec<u64>) = sel.iter().map(|d| (d.start, d.count)).unzip();
    let bytes_of = |v: &[u64]| {
        v.iter()
            .try_fold(es, |acc, &n| acc.checked_mul(n))
            .ok_or_else(|| Error::Io(format!("extent {v:?} overflows")))
    };
    let want = bytes_of(&count)?;
    if out.len() as u64 != want {
        return Err(Error::Value(format!(
            "out holds {} bytes, the selection {want}",
            out.len()
        )));
    }
    let zero = vec![0u64; shape.len()];
    check_stored(file, plan)?;
    let b = |x: u64| x as usize * es as usize;
    match &plan.layout {
        Layout::Contiguous(None, _) => fill(out, unwritten(plan)?),
        Layout::Compact(data) => {
            copy_box(data, out, b(1), (shape, &start), (&count, &zero), &count)?
        }
        Layout::Contiguous(Some(at), _) => {
            runs(shape, &start, &count, &zero, &count, |s, t, n| {
                file.read_exact_at(&mut out[b(t)..b(t + n)], at + s * es)
                    .map_err(|e| Error::Io(format!("contiguous read: {e}")))
            })?
        }
        Layout::Chunked { dims, entries } => {
            if count.contains(&0) {
                return Ok(());
            }
            let file_len = file.metadata().map_err(|e| Error::Io(e.to_string()))?.len();
            let chunk_bytes = bytes_of(dims)?;
            // libhdf5 caps a chunk at 4 GiB; a larger one is a corrupt layout, not an allocation to try.
            if chunk_bytes >= 1 << 32 {
                return Err(Error::Io(format!(
                    "chunk of {chunk_bytes} bytes exceeds the HDF5 4 GiB limit"
                )));
            }
            let chunk_bytes = chunk_bytes as usize;
            let first: Vec<u64> = start.iter().zip(dims).map(|(s, c)| s / c).collect();
            let last: Vec<u64> = (0..dims.len())
                .map(|k| (start[k] + count[k] - 1) / dims[k])
                .collect();
            let mut c = first.clone();
            // Unfiltered chunks are plain file bytes: the page cache holds them already. Filtered
            // ones are cached unless this process turned the cache off (default on, 2026-12-06).
            let name: Option<Arc<str>> = (!plan.filters.is_empty()
                && read_cache::chunk_budget() > 0)
                .then(|| plan.name.as_str().into());
            let keep_whole =
                read_cache::configured() && chunk_bytes as u64 <= read_cache::chunk_budget();
            let key = |addr: u64| {
                name.as_ref()
                    .map(|n| BlockKey::H5Chunk(id, n.clone(), addr))
            };
            let sized = |b: read_cache::Block| {
                if b.len() == chunk_bytes {
                    Ok(b)
                } else {
                    Err(Error::Io(format!(
                        "cached chunk holds {} bytes, expected {chunk_bytes}",
                        b.len()
                    )))
                }
            };
            let n = dims.len();
            // Narrow partial chunks along the last axis wait in `group` and are copied together.
            let narrow = count[n - 1] > dims[n - 1];
            let mut group: Vec<Waiting> = Vec::new();
            let mut pool: Vec<Vec<u8>> = Vec::new();
            let cap = group_len(dims[n - 1] * es, chunk_bytes);
            loop {
                let origin: Vec<u64> = c.iter().zip(dims).map(|(i, d)| i * d).collect();
                let lo: Vec<u64> = (0..dims.len()).map(|k| start[k].max(origin[k])).collect();
                let ext: Vec<u64> = (0..dims.len())
                    .map(|k| (start[k] + count[k]).min(origin[k] + dims[k]) - lo[k])
                    .collect();
                let src_o: Vec<u64> = (0..dims.len()).map(|k| lo[k] - origin[k]).collect();
                let dst_o: Vec<u64> = (0..dims.len()).map(|k| lo[k] - start[k]).collect();
                let whole =
                    ext == *dims && ext[..run_axis(dims, &count, &ext)].iter().all(|&x| x == 1);
                let entry = entries.get(&origin);
                let grouped = narrow && !whole && entry.is_some() && (ext[n - 1] * es) < LINE;
                if !group.is_empty() && (!grouped || c[n - 1] == first[n - 1] || group.len() == cap)
                {
                    flush_group(&mut group, &mut pool, out, b(1), dims, &count)?;
                }
                match entry {
                    None => {
                        let pattern = unwritten(plan)?;
                        runs(dims, &src_o, &count, &dst_o, &ext, |_, t, n| {
                            fill(&mut out[b(t)..b(t + n)], pattern);
                            Ok(())
                        })?
                    }
                    Some(e) if whole => {
                        let t0 = b(dst_o.iter().zip(strides(&count)).map(|(o, s)| o * s).sum());
                        let dst = &mut out[t0..t0 + chunk_bytes];
                        // A chunk used whole is cached only under an explicitly configured
                        // budget: a later whole read is then a copy, not a decode.
                        let fp = || read_cache::fingerprint(file, e.address, e.size);
                        match key(e.address).filter(|_| keep_whole) {
                            Some(k) => match read_cache::lookup(&k, &fp) {
                                Some(blk) => dst.copy_from_slice(&sized(blk)?),
                                None => {
                                    decode_chunk(file, file_len, plan, e, dst)?;
                                    read_cache::keep(k, &fp, dst.to_vec());
                                }
                            },
                            None => decode_chunk(file, file_len, plan, e, dst)?,
                        }
                    }
                    Some(e) => {
                        let filtered = !plan.filters.is_empty();
                        chunk_fits(file_len, filtered, e.address, e.size, chunk_bytes)?;
                        // Only a chunk the selection uses partly goes through the cache: a later
                        // selection reuses the rest of it. One used whole decodes as uncached.
                        let blk = match key(e.address) {
                            Some(k) if ext != *dims => {
                                let fp = || read_cache::fingerprint(file, e.address, e.size);
                                Some(sized(read_cache::decoded(k, &fp, || {
                                    let mut v = try_zeroed(chunk_bytes, "an HDF5 chunk")?;
                                    decode_chunk(file, file_len, plan, e, &mut v)?;
                                    Ok(v)
                                })?)?)
                            }
                            _ => None,
                        };
                        let held = match blk {
                            Some(b) => Held::Cached(b),
                            None => {
                                let mut v = pool.pop().unwrap_or_default();
                                v.resize(chunk_bytes, 0);
                                decode_chunk(file, file_len, plan, e, &mut v)?;
                                Held::Owned(v)
                            }
                        };
                        if grouped {
                            group.push((held, src_o, dst_o, ext));
                        } else {
                            copy_box(
                                held.bytes(),
                                out,
                                b(1),
                                (dims, &src_o),
                                (&count, &dst_o),
                                &ext,
                            )?;
                            held.recycle(&mut pool);
                        }
                    }
                }
                let mut k = dims.len();
                loop {
                    if k == 0 {
                        return flush_group(&mut group, &mut pool, out, b(1), dims, &count);
                    }
                    k -= 1;
                    c[k] += 1;
                    if c[k] <= last[k] {
                        break;
                    }
                    c[k] = first[k];
                }
            }
        }
    }
    Ok(())
}
