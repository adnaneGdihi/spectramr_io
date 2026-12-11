//! The chunk grid of one HDF5 box read, and the parallel decode of the filtered chunks it uses
//! whole. Each such chunk is a contiguous window of the output, so the windows are disjoint and
//! decode on `scoped_par` threads straight into place; the serial walk in `hdf5_data` then skips
//! them. A chunk's bytes are decoded by the same `decode_chunk` either way, so the output does not
//! depend on the thread count. Chunks used partly are read ahead ([`Ahead`]). In a loader worker
//! (`RAYON_NUM_THREADS=1`) nothing changes.

use super::hdf5::{Plan, Result};
use super::hdf5_filters::{chunk_fits, decode_chunk};
use super::hdf5_runs::{run_axis, strides};
use super::limits::try_zeroed;
use super::scoped_par;
use hdf5_reader::chunk_index::ChunkEntry;
use std::collections::HashMap;
use std::fs::File;

/// Where chunk `c` of the grid meets the selection `(start, count)`.
pub(super) struct ChunkBox {
    pub origin: Vec<u64>,
    /// The box's first element, relative to the chunk and to the output.
    pub src_o: Vec<u64>,
    pub dst_o: Vec<u64>,
    pub ext: Vec<u64>,
    /// The chunk is used whole and lands as one contiguous run of the output.
    pub whole: bool,
}

pub(super) fn chunk_box(c: &[u64], dims: &[u64], start: &[u64], count: &[u64]) -> ChunkBox {
    let n = dims.len();
    let origin: Vec<u64> = c.iter().zip(dims).map(|(i, d)| i * d).collect();
    let lo: Vec<u64> = (0..n).map(|k| start[k].max(origin[k])).collect();
    let ext: Vec<u64> = (0..n)
        .map(|k| (start[k] + count[k]).min(origin[k] + dims[k]) - lo[k])
        .collect();
    let whole = ext == dims && ext[..run_axis(dims, count, &ext)].iter().all(|&x| x == 1);
    ChunkBox {
        src_o: (0..n).map(|k| lo[k] - origin[k]).collect(),
        dst_o: (0..n).map(|k| lo[k] - start[k]).collect(),
        origin,
        ext,
        whole,
    }
}

/// Every grid index from `first` to `last` inclusive, in C order.
pub(super) fn grid(first: &[u64], last: &[u64]) -> impl Iterator<Item = Vec<u64>> {
    let mut c = Some(first.to_vec());
    let (first, last) = (first.to_vec(), last.to_vec());
    std::iter::from_fn(move || {
        let cur = c.take()?;
        let mut next = cur.clone();
        for k in (0..next.len()).rev() {
            next[k] += 1;
            if next[k] <= last[k] {
                c = Some(next);
                break;
            }
            next[k] = first[k];
        }
        Some(cur)
    })
}

/// Decodes the written chunks the selection uses whole into `out` in parallel, when the dataset is
/// filtered and there are at least two of them and a MiB of output; returns whether it did, in
/// which case the caller must not decode a whole chunk again.
#[allow(clippy::too_many_arguments)]
pub(super) fn decode_whole_par(
    file: &File,
    file_len: u64,
    plan: &Plan,
    entries: &HashMap<Vec<u64>, ChunkEntry>,
    dims: &[u64],
    (start, count): (&[u64], &[u64]),
    (first, last): (&[u64], &[u64]),
    chunk_bytes: usize,
    out: &mut [u8],
) -> Result<bool> {
    // No chunk can be whole unless the selection spans a chunk on every axis: skip the grid walk.
    if plan.filters.is_empty()
        || out.len() < 2 * chunk_bytes
        || count.iter().zip(dims).any(|(c, d)| c < d)
    {
        return Ok(false);
    }
    let threads = scoped_par::threads()?;
    if threads < 2 {
        return Ok(false);
    }
    let es = plan.elem.size();
    let st = strides(count);
    let mut wins: Vec<(usize, &ChunkEntry)> = grid(first, last)
        .filter_map(|c| {
            let bx = chunk_box(&c, dims, start, count);
            let e = entries.get(&bx.origin).filter(|_| bx.whole)?;
            let t: u64 = bx.dst_o.iter().zip(&st).map(|(o, s)| o * s).sum();
            Some((t as usize * es, e))
        })
        .collect();
    let n = scoped_par::threads_for(wins.len() * chunk_bytes, threads);
    if wins.len() < 2 || n < 2 {
        return Ok(false);
    }
    wins.sort_unstable_by_key(|w| w.0);
    let mut jobs = Vec::with_capacity(wins.len());
    let (mut rest, mut at) = (out, 0usize);
    for (t0, e) in wins {
        // Disjoint by construction; a corrupt overlap is refused rather than split.
        let (_, tail) = std::mem::take(&mut rest)
            .split_at_mut_checked(t0.checked_sub(at).ok_or_else(overlap)?)
            .ok_or_else(overlap)?;
        let (win, tail) = tail.split_at_mut_checked(chunk_bytes).ok_or_else(overlap)?;
        jobs.push((win, e));
        (rest, at) = (tail, t0 + chunk_bytes);
    }
    scoped_par::try_for_each_owned(jobs, n, |(win, e)| {
        decode_chunk(file, file_len, plan, e, win)
    })?;
    Ok(true)
}

/// Decoded bytes the read-ahead holds at once: a window of the next partial chunks.
const AHEAD_BYTES: usize = 64 << 20;

/// Read-ahead for the chunks a selection uses partly (an M4Raw column chunk serves 1/18 of itself
/// to a slice). On a chunk the serial walk must decode, the next partial chunks in walk order, up
/// to [`AHEAD_BYTES`], are decoded on `scoped_par` threads and handed out as the walk reaches them.
/// It runs only on a miss, so a cache hit decodes nothing ahead and the cache counts are the serial
/// walk's; a chunk decoded ahead and then found cached is the only waste.
pub(super) struct Ahead<'a> {
    pub file: &'a File,
    pub file_len: u64,
    pub plan: &'a Plan,
    pub entries: &'a HashMap<Vec<u64>, ChunkEntry>,
    pub dims: &'a [u64],
    pub sel: (&'a [u64], &'a [u64]),
    /// Off: every chunk is decoded when the walk reaches it.
    pub enabled: bool,
    pub grid: (&'a [u64], &'a [u64]),
    pub chunk_bytes: usize,
    held: HashMap<u64, Vec<u8>>,
}

impl<'a> Ahead<'a> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        file: &'a File,
        file_len: u64,
        plan: &'a Plan,
        entries: &'a HashMap<Vec<u64>, ChunkEntry>,
        dims: &'a [u64],
        sel: (&'a [u64], &'a [u64]),
        grid: (&'a [u64], &'a [u64]),
        chunk_bytes: usize,
    ) -> Self {
        let held = HashMap::new();
        Ahead {
            file,
            file_len,
            plan,
            entries,
            dims,
            sel,
            enabled: true,
            grid,
            chunk_bytes,
            held,
        }
    }

    /// Chunk `c`'s decoded bytes (entry `e`), from the window or decoded now.
    pub fn take(&mut self, c: &[u64], e: &ChunkEntry, mut buf: Vec<u8>) -> Result<Vec<u8>> {
        if self.enabled
            && !self.held.contains_key(&e.address)
            && !self.plan.filters.is_empty()
            && scoped_par::threads()? > 1
        {
            // What is left of the last window was found cached; drop it before the next one.
            self.held.clear();
            self.fill_from(c)?;
        }
        if let Some(v) = self.held.remove(&e.address) {
            return Ok(v);
        }
        buf.resize(self.chunk_bytes, 0);
        decode_chunk(self.file, self.file_len, self.plan, e, &mut buf)?;
        Ok(buf)
    }

    /// Decodes the partial chunks from `c` on, in walk order, up to the window, in parallel.
    fn fill_from(&mut self, c: &[u64]) -> Result<()> {
        let (start, count) = self.sel;
        let cap = (AHEAD_BYTES / self.chunk_bytes.max(1)).max(1);
        let jobs: Vec<&ChunkEntry> = grid(self.grid.0, self.grid.1)
            .skip_while(|g| g.as_slice() != c)
            .filter_map(|g| {
                let bx = chunk_box(&g, self.dims, start, count);
                self.entries.get(&bx.origin).filter(|_| !bx.whole)
            })
            .take(cap)
            .collect();
        if jobs.len() < 2 {
            return Ok(());
        }
        let filtered = !self.plan.filters.is_empty();
        let got = scoped_par::try_map(&jobs, |e| {
            chunk_fits(self.file_len, filtered, e.address, e.size, self.chunk_bytes)?;
            let mut v = try_zeroed(self.chunk_bytes, "an HDF5 chunk")?;
            decode_chunk(self.file, self.file_len, self.plan, e, &mut v)?;
            Ok::<_, super::hdf5::Error>((e.address, v))
        })?;
        self.held.extend(got);
        Ok(())
    }
}

fn overlap() -> super::hdf5::Error {
    super::hdf5::Error::Io("whole chunks overlap in the output".into())
}

#[cfg(test)]
#[path = "hdf5_prefetch_tests.rs"]
mod tests;
