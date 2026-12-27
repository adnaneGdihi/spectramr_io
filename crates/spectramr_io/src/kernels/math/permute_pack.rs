//! The large transpose of [`super::permute`]'s walk, one block at a time inside the L2 cache.
//!
//! A block copies runs of the source axis `q` into a buffer, transposes it into a second one, and
//! writes each output row from that in one contiguous run, casting on that write. The source and the
//! output are touched only in long runs, never at the short steps of a tile, whose strides are often
//! powers of two. Elements of up to four bytes are transposed in registers.

use super::super::super::core::dtype::Sample;
use super::super::simd::{self, Job, Vf};
use super::permute::{Map, TILE};

/// The longest output run of a block, in elements.
const COLS: usize = 256;
/// Bytes of one of the two buffers.
const BLOCK_BYTES: usize = 128 << 10;
/// Whether a transpose of extents `full` of an array of `n` elements `S` is packed: below these
/// counts the tiles are as fast.
pub(super) fn packs<S>(full: (usize, usize), n: usize) -> bool {
    let least = if size_of::<S>() <= 2 {
        1 << 16
    } else {
        1 << 18
    };
    n >= least && full.0 >= TILE && full.1 >= TILE
}

/// The buffers of one thread's blocks.
pub(super) struct Pack<S> {
    /// Extents of `q` and of the innermost output axis, or of the flattened suffix.
    full: (usize, usize),
    /// Those of a block.
    block: (usize, usize),
    /// `rows[k * qw + qi]`: source run `k`.
    rows: Vec<S>,
    /// `turned[qi * lw + k]`: output run `qi`.
    turned: Vec<S>,
}

impl<S: Sample> Pack<S> {
    /// The buffers for a transpose of all of `src`, or `None` for one that [`packs`] leaves to tiles.
    pub(super) fn for_transpose(src: &[S], full: (usize, usize)) -> Option<Self> {
        if !packs::<S>(full, src.len()) {
            return None;
        }
        let cols = full.1.min(COLS);
        let rows = (BLOCK_BYTES / (cols * size_of::<S>())).max(TILE);
        let block = (full.0.min(rows), cols);
        let buf = vec![src[0]; block.0 * block.1];
        Some(Self {
            full,
            block,
            turned: buf.clone(),
            rows: buf,
        })
    }

    /// `to[qi * q_d + k] = f(from[start(k) + qi])` for every `qi`, `k` of the two axes. `start` is
    /// asked for `k = 0, 1, ..` in order, once for each block of `q`.
    pub(super) fn turn<D, M: Map<S, D>>(
        &mut self,
        from: &[S],
        mut start: impl FnMut(usize) -> usize,
        to: &mut [D],
        q_d: usize,
        f: &M,
    ) {
        for qb in (0..self.full.0).step_by(self.block.0) {
            let qw = self.block.0.min(self.full.0 - qb);
            for lb in (0..self.full.1).step_by(self.block.1) {
                let lw = self.block.1.min(self.full.1 - lb);
                for (k, row) in self.rows.chunks_exact_mut(qw).take(lw).enumerate() {
                    let at = start(lb + k) + qb;
                    row.copy_from_slice(&from[at..at + qw]);
                }
                transpose(&self.rows[..lw * qw], &mut self.turned[..lw * qw], qw, lw);
                for (qi, row) in self.turned.chunks_exact(lw).take(qw).enumerate() {
                    let at = (qb + qi) * q_d + lb;
                    f.run(&mut to[at..at + lw], row);
                }
            }
        }
    }
}

/// `b[q * rows + k] = a[k * cols + q]`.
fn transpose<S: Sample>(a: &[S], b: &mut [S], cols: usize, rows: usize) {
    let edge = match size_of::<S>() {
        #[cfg(target_arch = "x86_64")]
        1 => x86::bytes(a, b, cols, rows),
        #[cfg(target_arch = "x86_64")]
        2 => x86::pairs(a, b, cols, rows),
        4 => {
            simd::run(Four { a, b, cols, rows });
            simd::lanes()
        }
        _ => usize::MAX,
    };
    // What the whole blocks of `edge` leave.
    let (c0, r0) = (cols / edge * edge, rows / edge * edge);
    tiles(a, b, (cols, rows), (0..c0, r0..rows));
    tiles(a, b, (cols, rows), (c0..cols, 0..rows));
}

/// The whole register blocks of [`transpose`], for elements of four bytes, moved as `f32`.
pub(super) struct Four<'a, S> {
    pub a: &'a [S],
    pub b: &'a mut [S],
    pub cols: usize,
    pub rows: usize,
}

impl<S: Sample> Job for Four<'_, S> {
    #[inline(always)]
    fn run<V: Vf>(self) {
        let Self { a, b, cols, rows } = self;
        assert!(size_of::<S>() == 4 && a.len() == cols * rows && b.len() == a.len() && V::L <= 16);
        for q in (0..cols / V::L * V::L).step_by(V::L) {
            for k in (0..rows / V::L * V::L).step_by(V::L) {
                let mut r = [V::splat(0.0); 16];
                // SAFETY: `q + L <= cols` and `k + L <= rows`, so by the lengths asserted above the
                // `L` runs of `L` 4-byte elements read from `a`, and those written to `b`, are in
                // bounds; `r` holds at least `L` registers. A `Sample` has no padding and takes
                // every bit pattern, and the registers only move bits.
                unsafe {
                    let from = a.as_ptr().add(k * cols + q).cast::<f32>();
                    for (i, r) in r[..V::L].iter_mut().enumerate() {
                        *r = V::load(from.add(i * cols));
                    }
                    V::transpose(r.as_mut_ptr());
                    let to = b.as_mut_ptr().add(q * rows + k).cast::<f32>();
                    for (i, r) in r[..V::L].iter().enumerate() {
                        r.store(to.add(i * rows));
                    }
                }
            }
        }
    }
}

/// The part `qs` x `ks` of [`transpose`], in tiles.
pub(super) fn tiles<S: Copy>(
    a: &[S],
    b: &mut [S],
    (cols, rows): (usize, usize),
    (qs, ks): (std::ops::Range<usize>, std::ops::Range<usize>),
) {
    for qb in qs.clone().step_by(TILE) {
        for kb in ks.clone().step_by(TILE) {
            let ke = ks.end.min(kb + TILE);
            for q in qb..qs.end.min(qb + TILE) {
                for (k, out) in (kb..ke).zip(&mut b[q * rows + kb..q * rows + ke]) {
                    *out = a[k * cols + q];
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::Sample;
    use std::arch::x86_64::*;

    /// The whole blocks of [`super::transpose`], for elements of one byte; returns their edge.
    pub(super) fn bytes<S: Sample>(a: &[S], b: &mut [S], cols: usize, rows: usize) -> usize {
        // SAFETY: SSE2 is part of x86-64.
        blocks::<S, 16>(a, b, cols, rows, |x, y| unsafe {
            (_mm_unpacklo_epi8(x, y), _mm_unpackhi_epi8(x, y))
        })
    }

    /// The same for elements of two bytes.
    pub(super) fn pairs<S: Sample>(a: &[S], b: &mut [S], cols: usize, rows: usize) -> usize {
        // SAFETY: SSE2 is part of x86-64.
        blocks::<S, 8>(a, b, cols, rows, |x, y| unsafe {
            (_mm_unpacklo_epi16(x, y), _mm_unpackhi_epi16(x, y))
        })
    }

    /// The whole `L` x `L` blocks, `L` elements to a register; `zip` interleaves two of them.
    #[inline(always)]
    fn blocks<S: Sample, const L: usize>(
        a: &[S],
        b: &mut [S],
        cols: usize,
        rows: usize,
        zip: impl Fn(__m128i, __m128i) -> (__m128i, __m128i),
    ) -> usize {
        assert!(size_of::<[S; L]>() == 16 && a.len() == cols * rows && b.len() == a.len());
        for q in (0..cols / L * L).step_by(L) {
            for k in (0..rows / L * L).step_by(L) {
                // SAFETY: `q + L <= cols` and `k + L <= rows`, so by the lengths asserted above the
                // `L` runs of `L` elements, 16 bytes each, are inside `a`. A `Sample` has no padding.
                let mut r: [__m128i; L] = std::array::from_fn(|i| unsafe {
                    _mm_loadu_si128(a.as_ptr().add((k + i) * cols + q).cast())
                });
                // Each round deals the two halves into one another; log2 L turn the index round.
                for _ in 0..L.trailing_zeros() {
                    let t = r;
                    for i in 0..L / 2 {
                        (r[2 * i], r[2 * i + 1]) = zip(t[i], t[i + L / 2]);
                    }
                }
                for (i, r) in r.into_iter().enumerate() {
                    // SAFETY: as above, for `b`; a `Sample` takes every bit pattern.
                    unsafe { _mm_storeu_si128(b.as_mut_ptr().add((q + i) * rows + k).cast(), r) };
                }
            }
        }
        L
    }
}
