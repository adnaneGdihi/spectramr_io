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

use super::math::elem::Elem;
use multiversion::multiversion;

/// `f32(1 / sqrt(2))`, the owner's float64 filter tap rounded.
pub const S: f32 = std::f64::consts::FRAC_1_SQRT_2 as f32;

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
pub fn level<T: Elem + Default>(
    data: &mut [T],
    rows: usize,
    cols: usize,
    stride: usize,
    axis: Axis,
    inverse: bool,
    line: &mut Vec<T>,
) {
    if axis == Axis::Rows {
        return level_rows(data, rows, cols, stride, inverse, line);
    }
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
            let (p, q) = (a.scale(S).plus(b.scale(S)), a.scale(S).plus(b.scale(-S)));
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

/// [`level`] down the columns, whole rows at a time from a copy of the block: the same products
/// and sums per element as the column walk, in contiguous (vectorised) row loops.
fn level_rows<T: Elem + Default>(
    data: &mut [T],
    rows: usize,
    cols: usize,
    stride: usize,
    inverse: bool,
    tmp: &mut Vec<T>,
) {
    debug_assert!(rows.is_multiple_of(2));
    let half = rows / 2;
    tmp.clear();
    for r in 0..rows {
        tmp.extend_from_slice(&data[r * stride..r * stride + cols]);
    }
    for k in 0..half {
        let (a, b, i, j) = if inverse {
            (k, half + k, 2 * k, 2 * k + 1)
        } else {
            (2 * k, 2 * k + 1, k, half + k)
        };
        let (ra, rb) = (&tmp[a * cols..][..cols], &tmp[b * cols..][..cols]);
        pair_row(ra, rb, &mut data[i * stride..][..cols], S);
        pair_row(ra, rb, &mut data[j * stride..][..cols], -S);
    }
}

/// `o = a S + b sb` per element (`sb` is `S` or `-S`), in [`level`]'s order.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn pair_row<T: Elem>(a: &[T], b: &[T], o: &mut [T], sb: f32) {
    for ((o, &a), &b) in o.iter_mut().zip(a).zip(b) {
        *o = a.scale(S).plus(b.scale(sb));
    }
}

/// The `levels`-level transform of an `h x w` plane (`inverse`: its inverse); `h` and `w` must be
/// multiples of `2^levels`.
pub fn plane<T: Elem + Default>(plane: &mut [T], h: usize, w: usize, levels: usize, inverse: bool) {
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
