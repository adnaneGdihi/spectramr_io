//! [`Space`] on host slices. Every operation cuts its vectors into chunks of at most [`CHUNK`]
//! elements that never straddle two items, and runs them on `scoped_par`; a reduction adds its
//! chunks in order. So a result depends on neither the thread count nor the rest of the batch.

use super::space::{C32, Coef, Coils, Corner};
use crate::core::error::{Error, Result};
use crate::core::scoped_par::{map_runs, threads_for, try_for_each_owned, try_for_each_run};
use crate::kernels::wavelet::Bank;
use crate::rng::Stream;
use std::marker::PhantomData;
use std::ops::Range;
use std::sync::atomic::{AtomicU64, Ordering};

#[path = "space_cpu_coils.rs"]
mod coils;
#[path = "space_cpu_gram.rs"]
mod gram;
#[path = "space_cpu_ops.rs"]
mod ops;

/// Elements of a chunk: 32 KiB of complex64.
const CHUNK: usize = 4096;

/// A vector: the solve's own buffer, or the caller's.
pub enum CpuVector<'a> {
    Own(Vec<C32>),
    In(&'a [C32]),
    Out(&'a mut [C32]),
}

impl CpuVector<'_> {
    pub fn get(&self) -> &[C32] {
        match self {
            CpuVector::Own(v) => v,
            CpuVector::In(v) => v,
            CpuVector::Out(v) => v,
        }
    }

    pub(super) fn get_mut(&mut self) -> Result<&mut [C32]> {
        match self {
            CpuVector::Own(v) => Ok(v),
            CpuVector::Out(v) => Ok(v),
            CpuVector::In(_) => Err(Error::Runtime("a solver wrote to an input vector".into())),
        }
    }
}

/// Weights: the solve's own, or the caller's.
pub enum CpuWeights<'a> {
    Own(Vec<f32>),
    In(&'a [f32]),
    /// In the DFT's order, with what the fused normal operator needs.
    Dft(Box<gram::Dft>),
}

impl CpuWeights<'_> {
    pub fn get(&self) -> &[f32] {
        match self {
            CpuWeights::Own(v) => v,
            CpuWeights::Dft(d) => &d.w,
            CpuWeights::In(v) => v,
        }
    }
}

/// Per-item float64 values, as bits so a shared reference can be written.
pub struct CpuScalars(Vec<AtomicU64>);

impl CpuScalars {
    pub(super) fn filled(items: usize, v: f64) -> Self {
        CpuScalars((0..items).map(|_| AtomicU64::new(v.to_bits())).collect())
    }

    pub(super) fn at(&self, i: usize) -> f64 {
        f64::from_bits(self.0[i].load(Ordering::Relaxed))
    }

    pub(super) fn put(&self, i: usize, v: f64) {
        self.0[i].store(v.to_bits(), Ordering::Relaxed);
    }

    pub fn get(&self) -> Vec<f64> {
        (0..self.0.len()).map(|i| self.at(i)).collect()
    }
}

impl Coef<'_, CpuScalars> {
    pub(super) fn at(&self, i: usize) -> f64 {
        self.s.map_or(self.k, |s| self.k * s.at(i))
    }
}

pub struct CpuSpace<'a> {
    items: usize,
    pub(super) threads: usize,
    _borrow: PhantomData<&'a ()>,
}

pub(super) fn same(what: &str, a: usize, b: usize) -> Result<()> {
    if a != b {
        return Err(Error::Value(format!("{what}: {a} elements against {b}")));
    }
    Ok(())
}

impl<'a> CpuSpace<'a> {
    pub fn new(items: usize, threads: usize) -> Self {
        CpuSpace {
            items,
            threads,
            _borrow: PhantomData,
        }
    }

    /// The host threads a solve may use.
    pub(super) fn threads(&self) -> usize {
        self.threads
    }

    pub(super) fn per_item(&self, len: usize) -> Result<usize> {
        if self.items == 0 || !len.is_multiple_of(self.items) {
            return Err(Error::Value(format!(
                "a vector of {len} elements does not hold {} items",
                self.items
            )));
        }
        Ok(len / self.items)
    }

    /// `f(item, first element, chunk)` over every chunk of `y`.
    pub(super) fn each(
        &self,
        y: &mut [C32],
        f: impl Fn(usize, usize, &mut [C32]) + Sync,
    ) -> Result<()> {
        let n = self.per_item(y.len())?;
        if n == 0 {
            return Ok(());
        }
        let t = threads_for(2 * std::mem::size_of_val(y), self.threads);
        let parts: Vec<(usize, usize, &mut [C32])> = (y.chunks_mut(n).enumerate())
            .flat_map(|(i, v)| {
                (v.chunks_mut(CHUNK).enumerate()).map(move |(k, c)| (i, i * n + k * CHUNK, c))
            })
            .collect();
        try_for_each_owned(parts, t, |(i, at, c)| {
            f(i, at, c);
            Ok(())
        })
    }

    /// `out[item]` = the item's chunks of `step` elements through `f(range)`, folded in order.
    pub(super) fn reduce_by(
        &self,
        len: usize,
        step: usize,
        out: &CpuScalars,
        fold: fn(f64, f64) -> f64,
        f: impl Fn(Range<usize>) -> f64 + Sync,
    ) -> Result<()> {
        let n = self.per_item(len)?;
        let parts: Vec<(usize, usize)> = (0..self.items)
            .flat_map(|i| (0..n).step_by(step.max(1)).map(move |k| (i, k)))
            .collect();
        let sums = map_runs(&parts, threads_for(16 * len, self.threads), |run| {
            (run.iter())
                .map(|&(i, k)| f(i * n + k..i * n + (k + step).min(n)))
                .collect::<Vec<f64>>()
        });
        let mut acc = vec![0.0; self.items];
        for (&(i, _), v) in parts.iter().zip(sums.iter().flatten()) {
            acc[i] = fold(acc[i], *v);
        }
        acc.iter().enumerate().for_each(|(i, &v)| out.put(i, v));
        Ok(())
    }

    /// The sum over chunks.
    pub(super) fn reduce(
        &self,
        len: usize,
        out: &CpuScalars,
        f: impl Fn(Range<usize>) -> f64 + Sync,
    ) -> Result<()> {
        self.reduce_by(len, CHUNK, out, |a, b| a + b, f)
    }

    /// `f(item, row)` over the rows of every `(h, w)` plane, less each row's part in `corner`.
    pub(super) fn outside(
        &self,
        (h, w): (usize, usize),
        (ch, cw): Corner,
        x: &mut [C32],
        f: impl Fn(usize, &mut [C32]) + Sync,
    ) -> Result<()> {
        let n = self.per_item(x.len())?;
        same("planes", x.len() % (h * w).max(1), 0)?;
        let t = threads_for(4 * std::mem::size_of_val(x), self.threads);
        try_for_each_run(x, w, t, |first, run| {
            for (k, row) in run.chunks_mut(w).enumerate() {
                let r = first + k;
                let from = if r % h < ch { cw } else { 0 };
                f(r * w / n, &mut row[from..]);
            }
            Ok(())
        })
    }

    /// `f((item, frame, coil), plane)` over every plane of the coil data.
    pub(super) fn coil_planes(
        &self,
        c: &Coils,
        y: &mut [C32],
        f: impl Fn((usize, usize, usize), &mut [C32]) + Sync,
    ) -> Result<()> {
        same("coil data", y.len(), self.items * c.data())?;
        let t = threads_for(2 * std::mem::size_of_val(y), self.threads);
        try_for_each_run(y, c.grid.plane(), t, |first, run| {
            for (k, p) in run.chunks_mut(c.grid.plane()).enumerate() {
                let (q, coil) = ((first + k) / c.coils, (first + k) % c.coils);
                f((q / c.grid.frames, q % c.grid.frames, coil), p);
            }
            Ok(())
        })
    }

    /// Zeroes `corner` of every plane.
    pub(super) fn corner(
        &self,
        (h, w): (usize, usize),
        (ch, cw): Corner,
        x: &mut [C32],
    ) -> Result<()> {
        for p in x.chunks_mut((h * w).max(1)) {
            p.chunks_mut(w)
                .take(ch)
                .for_each(|r| r[..cw].fill(C32::default()));
        }
        Ok(())
    }

    /// The same standard normal draw into every item.
    pub(super) fn draw(&self, seed: u64, x: &mut [C32]) -> Result<()> {
        let n = self.per_item(x.len())?;
        let mut draw = vec![0f32; 2 * n];
        Stream::from_owner_seed(seed).fill_normal_f32(0, &mut draw)?;
        for v in x.chunks_mut(n.max(1)) {
            for (z, d) in v.iter_mut().zip(draw.as_chunks::<2>().0) {
                *z = C32::new(d[0], d[1]);
            }
        }
        Ok(())
    }

    /// Every wavelet level of every plane of `x`, through `tmp`.
    pub(super) fn levels(
        &self,
        bank: &Bank,
        (h, w): (usize, usize),
        inverse: bool,
        (x, tmp): (&mut [C32], &mut [C32]),
    ) -> Result<()> {
        bank.coarse(h, w)?;
        same("wavelet", x.len(), tmp.len())?;
        same("planes", x.len() % (h * w), 0)?;
        // Fewer planes than threads: the threads work inside a plane.
        let within = x.len() / (h * w) < self.threads;
        let (outer, inner) = if within {
            (1, self.threads)
        } else {
            (self.threads, 1)
        };
        self.pairs((h * w, outer), x, tmp, |x, tmp| {
            bank.plane(x, (h, w), inverse, tmp, inner);
        })
    }

    /// `f(x plane, tmp plane)` over the `n`-element planes of two vectors.
    pub(super) fn pairs(
        &self,
        (n, threads): (usize, usize),
        x: &mut [C32],
        tmp: &mut [C32],
        f: impl Fn(&mut [C32], &mut [C32]) + Sync,
    ) -> Result<()> {
        let t = threads_for(8 * std::mem::size_of_val(x), threads);
        let planes: Vec<_> = x.chunks_mut(n).zip(tmp.chunks_mut(n)).collect();
        try_for_each_owned(planes, t, |(x, tmp)| {
            f(x, tmp);
            Ok(())
        })
    }
}

/// `n` zeros straight from the allocator: a page is mapped by the thread that first uses it, and one
/// that nothing uses never is. `vec![C32::default(); n]` writes them all on the caller.
pub(super) fn zeros(n: usize) -> Vec<C32> {
    let mut v = std::mem::ManuallyDrop::new(vec![0f32; 2 * n]);
    assert_eq!(v.capacity(), 2 * n);
    // SAFETY: `C32` is two `f32` (`repr(C)`) with the alignment of one, so `n` of them are this
    // allocation, in size, alignment and value; it has one owner, as `v` is not dropped.
    unsafe { Vec::from_raw_parts(v.as_mut_ptr().cast(), n, n) }
}
