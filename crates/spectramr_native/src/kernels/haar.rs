//! Orthonormal Haar wavelet (`physics/wavelet_ops.py::OrthogonalWavelet2D("haar")`'s
//! `analyse_axis` / `synthesise_axis`, the one wavelet owner) on real or complex float32 data,
//! one level along an axis of a 2-D block, and the multilevel separable transform of a plane in
//! the image-shaped coefficient layout (`catalogue/recon_cs.py::haar_transform` over `(H, W)`).
//!
//! One level along an axis of even length `n`: `lo_k = x_2k s + x_2k+1 s`, `hi_k = x_2k s + x_2k+1
//! (-s)`, written low band first (`[lo, hi]`); the inverse `x_2k = lo_k s + hi_k s`, `x_2k+1 =
//! lo_k s + hi_k (-s)`, `s = f32(1 / √2)`. A level of the plane transforms the block `(H >> l,
//! W >> l)` along H then W (the inverse: W then H, levels in reverse).
//!
//! Equivalence: the owner's order, product by product, each sum one rounding, complex data as
//! torch multiplies by a real tensor (`mul_real`) and adds (`add_alpha`): bitwise. Peak memory:
//! one line of the block.

use super::math::elementwise::{TimesReal, add_alpha};
use num_complex::Complex;

/// `f32(1 / sqrt(2))`, the owner's float64 filter tap rounded.
pub const S: f32 = std::f64::consts::FRAC_1_SQRT_2 as f32;

/// A value the transform combines: a product by a real tap and torch's sum.
pub trait Lane: TimesReal + Default {
    fn plus(self, other: Self) -> Self;
}

impl Lane for f32 {
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        self + other
    }
}

impl Lane for Complex<f32> {
    #[inline(always)]
    fn plus(self, other: Self) -> Self {
        add_alpha(self, other)
    }
}

/// Which axis of a row-major block a level runs along.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Down the columns (pairs of rows, the owner's `dim = -2`).
    Rows,
    /// Along each row (pairs of columns, `dim = -1`).
    Cols,
}

/// The `(step, count, lines, line step)` walk of `axis` over a `rows x cols` block at row
/// stride `stride`.
fn walk(axis: Axis, rows: usize, cols: usize, stride: usize) -> (usize, usize, usize, usize) {
    match axis {
        Axis::Rows => (stride, rows, cols, 1),
        Axis::Cols => (1, cols, rows, stride),
    }
}

/// One analysis (`inverse = false`) or synthesis level along `axis` of the `rows x cols` block at
/// the start of `data` (row stride `stride`); the axis length must be even.
pub fn level<T: Lane>(
    data: &mut [T],
    rows: usize,
    cols: usize,
    stride: usize,
    axis: Axis,
    inverse: bool,
    line: &mut Vec<T>,
) {
    let (step, n, lines, line_step) = walk(axis, rows, cols, stride);
    debug_assert!(n.is_multiple_of(2));
    let half = n / 2;
    line.clear();
    line.resize(n, T::default());
    for l in 0..lines {
        let at = l * line_step;
        for (k, v) in line.iter_mut().enumerate() {
            *v = data[at + k * step];
        }
        for k in 0..half {
            let (a, b) = if inverse {
                (line[k], line[half + k])
            } else {
                (line[2 * k], line[2 * k + 1])
            };
            let (p, q) = (a.times(S).plus(b.times(S)), a.times(S).plus(b.times(-S)));
            let (i, j) = if inverse {
                (2 * k, 2 * k + 1)
            } else {
                (k, half + k)
            };
            data[at + i * step] = p;
            data[at + j * step] = q;
        }
    }
}

/// The `levels`-level transform of an `h x w` plane (`inverse`: its inverse); `h` and `w` must be
/// multiples of `2^levels`.
pub fn plane<T: Lane>(plane: &mut [T], h: usize, w: usize, levels: usize, inverse: bool) {
    debug_assert!(h.is_multiple_of(1 << levels) && w.is_multiple_of(1 << levels));
    let mut line = Vec::with_capacity(h.max(w));
    let order: Vec<usize> = if inverse {
        (0..levels).rev().collect()
    } else {
        (0..levels).collect()
    };
    for l in order {
        let (rows, cols) = (h >> l, w >> l);
        let axes = if inverse {
            [Axis::Cols, Axis::Rows]
        } else {
            [Axis::Rows, Axis::Cols]
        };
        for axis in axes {
            level(plane, rows, cols, w, axis, inverse, &mut line);
        }
    }
}
