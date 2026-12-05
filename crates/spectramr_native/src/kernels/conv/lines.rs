//! The 1-D line engine: every line of a C-contiguous array along one axis, in bundles of
//! `LANES` lines gathered into a float64 tile `[position][lane]`, transformed, and written back.
//!
//! Each line's arithmetic does not depend on which bundle or thread it lands in, so results are
//! bitwise independent of the thread count. The interpolation prefilter (`kernels/interp`) uses
//! the same engine. Peak memory: `threads * LANES * (n + pad) * 8` bytes of tile.

use super::super::super::core::scoped_par;

/// Lines per bundle: one 64-byte cache line of float32 per position when the axis is strided.
pub const LANES: usize = 16;

/// The element types the engine reads and writes (computation is in float64).
pub trait Sample: Copy + Send + Sync + 'static {
    fn to_f64(self) -> f64;
    fn from_f64(v: f64) -> Self;
}

impl Sample for f32 {
    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
}

impl Sample for f64 {
    #[inline]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline]
    fn from_f64(v: f64) -> Self {
        v
    }
}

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
pub fn for_each_line<T: Sample>(
    src: Option<&[T]>,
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
            for lane in 0..lanes {
                let base = g.base(first + lane);
                for p in 0..g.n {
                    let at = base + p * g.inner;
                    // SAFETY: `at` indexes this bundle's own line inside the buffer (checked
                    // shape), read before this bundle writes it.
                    let v = match src {
                        Some(s) => s[at],
                        None => unsafe { *out.at(at) },
                    };
                    tile[(pad.0 + p) * lanes + lane] = v.to_f64();
                }
            }
            op(&mut tile[..rows * lanes], lanes, &mut res[..g.n * lanes]);
            for lane in 0..lanes {
                let base = g.base(first + lane);
                for p in 0..g.n {
                    // SAFETY: as above; no other bundle writes this line.
                    unsafe { *out.at(base + p * g.inner) = T::from_f64(res[p * lanes + lane]) };
                }
            }
        }
        Ok(())
    };
    let _ = scoped_par::try_for_each_run(&mut bundles, 1, threads, run);
}
