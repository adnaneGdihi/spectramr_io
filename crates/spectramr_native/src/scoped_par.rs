//! Fork-safe data parallelism for the readers: threads exist only for the duration of one call.
//!
//! A forked DataLoader worker inherits a rayon pool whose threads did not survive the fork, so
//! `par_iter` hangs in the child. Scoped threads are created and joined inside the call, so there is
//! no pool state to inherit. Workers set `RAYON_NUM_THREADS=1`, which this honours, so they run inline.

use std::thread;

/// Threads one call may use: `RAYON_NUM_THREADS` when set and positive, else the logical cores.
pub fn threads() -> usize {
    std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or_else(|| thread::available_parallelism().map_or(1, |n| n.get()))
}

/// `f` over every item in order, split into contiguous runs; the first error in item order wins.
pub fn try_map<I: Sync, O: Send, E: Send>(
    items: &[I],
    f: impl Fn(&I) -> Result<O, E> + Sync,
) -> Result<Vec<O>, E> {
    let n = threads().min(items.len()).max(1);
    if n == 1 {
        return items.iter().map(&f).collect();
    }
    let run = items.len().div_ceil(n);
    let parts: Vec<Result<Vec<O>, E>> = thread::scope(|s| {
        let hs: Vec<_> = items
            .chunks(run)
            .map(|c| s.spawn(|| c.iter().map(&f).collect::<Result<Vec<O>, E>>()))
            .collect();
        hs.into_iter()
            .map(|h| h.join().expect("reader thread panicked"))
            .collect()
    });
    let mut out = Vec::with_capacity(items.len());
    for p in parts {
        out.extend(p?);
    }
    Ok(out)
}

/// `f(item, slab)` where `slab` is the item's `slab`-long window of `out`; `slab == 0` passes `&mut []`.
pub fn try_for_each_slab<T: Send, I: Sync, E: Send>(
    out: &mut [T],
    slab: usize,
    items: &[I],
    f: impl Fn(&I, &mut [T]) -> Result<(), E> + Sync,
) -> Result<(), E> {
    let n = threads().min(items.len()).max(1);
    let run = items.len().div_ceil(n).max(1);
    let work = |is: &[I], dst: &mut [T]| -> Result<(), E> {
        for (k, it) in is.iter().enumerate() {
            f(
                it,
                if slab == 0 {
                    &mut []
                } else {
                    &mut dst[k * slab..(k + 1) * slab]
                },
            )?;
        }
        Ok(())
    };
    if n == 1 {
        return work(items, out);
    }
    let mut results: Vec<Result<(), E>> = Vec::new();
    thread::scope(|s| {
        let mut rest = out;
        let hs: Vec<_> = items
            .chunks(run)
            .map(|c| {
                let take = if slab == 0 { 0 } else { c.len() * slab };
                let (dst, tail) = std::mem::take(&mut rest).split_at_mut(take);
                rest = tail;
                s.spawn(|| work(c, dst))
            })
            .collect();
        results.extend(
            hs.into_iter()
                .map(|h| h.join().expect("reader thread panicked")),
        );
    });
    results.into_iter().collect()
}

#[cfg(test)]
#[path = "scoped_par_tests.rs"]
mod tests;
