//! The 1-D line engine: every line of a C-contiguous array along one axis, in bundles of
//! `LANES` lines gathered into a float64 tile `[position][lane]`, transformed, and written back.
//!
//! Each line's arithmetic does not depend on which bundle or thread it lands in, so results are
//! bitwise independent of the thread count. The interpolation prefilter (`kernels/interp`) uses
//! the same engine. Peak memory: `threads * LANES * (n + pad) * 8` bytes of tile.

use super::super::super::core::scoped_par;
use super::super::math::Real;

/// Lines per bundle: one 64-byte cache line of float32 per position when the axis is strided.
pub const LANES: usize = 16;

/// The element types the engine reads and writes (computation is in float64).
/// `shape` split around `axis`: `outer` lines-groups, the axis length `n`, the `inner` stride.
#[derive(Clone, Copy, Debug)]
pub struct Geom {
    pub outer: usize,
    pub n: usize,
    pub inner: usize,
}

impl Geom {
    pub fn of(shape: &[usize], axis: usize) -> Self {
        Geom {
            outer: shape[..axis].iter().product(),
            n: shape[axis],
            inner: shape[axis + 1..].iter().product(),
        }
    }
    fn lines(&self) -> usize {
        self.outer * self.inner
    }
    #[inline]
    fn base(&self, line: usize) -> usize {
        (line / self.inner) * self.n * self.inner + line % self.inner
    }
}

/// A raw view of the output that bundles write through. Bundles own disjoint lines.
struct Shared<T>(*mut T, usize);
// SAFETY: every bundle reads and writes only the elements of its own lines, which no other
// bundle touches, and the scope joins all threads before the borrow of the buffer ends.
unsafe impl<T: Send> Sync for Shared<T> {}
unsafe impl<T: Send> Send for Shared<T> {}

impl<T> Shared<T> {
    #[inline]
    fn at(&self, i: usize) -> *mut T {
        debug_assert!(i < self.1);
        // SAFETY: callers pass an index inside the buffer (checked shape).
        unsafe { self.0.add(i) }
    }
}

/// For every line along the axis: gather it (from `src`, else from `dst` in place) into the tile
/// rows `pad_before..pad_before + n`, call `op(tile, lanes, out)` with `out` of `n * lanes`
/// float64, and write `out` back into `dst`. `op` fills the padding rows itself.
pub fn for_each_line<S: Real, T: Real>(
    src: Option<&[S]>,
    dst: &mut [T],
    g: Geom,
    pad: (usize, usize),
    threads: usize,
    op: impl Fn(&mut [f64], usize, &mut [f64]) + Sync,
) {
    let lines = g.lines();
    if lines == 0 || g.n == 0 {
        return;
    }
    let rows = pad.0 + g.n + pad.1;
    let mut bundles: Vec<usize> = (0..lines.div_ceil(LANES)).collect();
    let out = Shared(dst.as_mut_ptr(), dst.len());
    let run = |_: usize, part: &mut [usize]| -> Result<(), ()> {
        let mut tile = vec![0f64; rows * LANES];
        let mut res = vec![0f64; g.n * LANES];
        for &b in part.iter() {
            let first = b * LANES;
            let lanes = LANES.min(lines - first);
            let base = g.base(first);
            // The bundle's lines sit side by side in memory: copy whole rows rather than walk each
            // line down a large stride (which thrashes one cache set per lane).
            let side = g.inner > 1 && first % g.inner + lanes <= g.inner;
            if side {
                for (p, row) in tile[pad.0 * lanes..(pad.0 + g.n) * lanes]
                    .chunks_exact_mut(lanes)
                    .enumerate()
                {
                    let at = base + p * g.inner;
                    match src {
                        Some(s) => {
                            for (v, x) in row.iter_mut().zip(&s[at..at + lanes]) {
                                *v = x.to_f64();
                            }
                        }
                        None => {
                            for (k, v) in row.iter_mut().enumerate() {
                                // SAFETY: this bundle's own lines, read before it writes them.
                                *v = unsafe { *out.at(at + k) }.to_f64();
                            }
                        }
                    }
                }
            } else {
                let mut bases = [0usize; LANES];
                for (lane, b) in bases[..lanes].iter_mut().enumerate() {
                    *b = g.base(first + lane);
                }
                for (p, row) in tile[pad.0 * lanes..(pad.0 + g.n) * lanes]
                    .chunks_exact_mut(lanes)
                    .enumerate()
                {
                    let off = p * g.inner;
                    match src {
                        Some(s) => {
                            for (v, &b) in row.iter_mut().zip(&bases) {
                                *v = s[b + off].to_f64();
                            }
                        }
                        // SAFETY: the index is this bundle's own line inside the buffer (checked
                        // shape), read before this bundle writes it.
                        None => {
                            for (v, &b) in row.iter_mut().zip(&bases) {
                                *v = unsafe { *out.at(b + off) }.to_f64();
                            }
                        }
                    }
                }
            }
            op(&mut tile[..rows * lanes], lanes, &mut res[..g.n * lanes]);
            if side {
                for (p, row) in res[..g.n * lanes].chunks_exact(lanes).enumerate() {
                    let at = base + p * g.inner;
                    for (k, &v) in row.iter().enumerate() {
                        // SAFETY: as above; no other bundle writes these lines.
                        unsafe { *out.at(at + k) = T::from_f64(v) };
                    }
                }
            } else {
                let mut bases = [0usize; LANES];
                for (lane, b) in bases[..lanes].iter_mut().enumerate() {
                    *b = g.base(first + lane);
                }
                for (p, row) in res[..g.n * lanes].chunks_exact(lanes).enumerate() {
                    for (&v, &b) in row.iter().zip(&bases) {
                        // SAFETY: as above; no other bundle writes this line.
                        unsafe { *out.at(b + p * g.inner) = T::from_f64(v) };
                    }
                }
            }
        }
        Ok(())
    };
    let _ = scoped_par::try_for_each_run(&mut bundles, 1, threads, run);
}
