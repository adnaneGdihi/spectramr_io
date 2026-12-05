//! The three reachable interpolators at a continuous index, in ITK 5.4's arithmetic.
//!
//! - nearest (`NearestNeighborInterpolateImageFunction`): `RoundHalfIntegerUp` per axis; the value
//!   is copied, so labels are bitwise.
//! - linear (`LinearInterpolateImageFunction::EvaluateOptimized`, 3-D): base `Floor(ci)` clamped
//!   to 0, weights `ci - base`; lerps along axis 0, then 1, then 2, each `a + (b - a) t` in float64.
//!   A weight `<= 0` or a neighbour past the last index skips that lerp (ITK's branches), so a
//!   NaN or infinity at a zero-weight neighbour does not leak in.
//! - cubic B-spline (`BSplineInterpolateImageFunction`, order 3): support `floor((float) ci) - 1`
//!   (ITK floors the coordinate after a float32 cast), the order-3 weight recurrences, mirror
//!   boundaries, and the 64-term sum with axis 0 fastest, all over float64 coefficients
//!   (`prefilter.rs`). ITK's single mirror step reads outside the image for a length-2 axis at
//!   `ci >= 1`; here the mirror repeats until the index is inside (a defined value where ITK's is not).

use super::super::math::pad::reflect_index;
use super::Pixel;
use super::grid::{itk_floor, itk_round};

/// A 3-D volume `(X, Y, Z)`, C-contiguous, ITK index `(i, j, k)` at `[i][j][k]`.
#[derive(Clone, Copy)]
pub struct Vol<'a, T> {
    pub data: &'a [T],
    pub size: [usize; 3],
}

impl<T: Copy> Vol<'_, T> {
    #[inline]
    fn at(&self, i: usize, j: usize, k: usize) -> T {
        self.data[(i * self.size[1] + j) * self.size[2] + k]
    }
}

/// The voxel ITK's nearest neighbour reads; `ci` must be inside the buffer.
#[inline]
pub fn nearest<T: Copy>(v: &Vol<'_, T>, ci: [f64; 3]) -> T {
    let idx = |a: usize| (itk_round(ci[a]).max(0) as usize).min(v.size[a] - 1);
    v.at(idx(0), idx(1), idx(2))
}

/// ITK's trilinear value in float64; `ci` must be inside the buffer.
#[inline]
pub fn linear<T: Pixel>(v: &Vol<'_, T>, ci: [f64; 3]) -> f64 {
    let mut b = [0usize; 3];
    let mut d = [0f64; 3];
    let mut has = [false; 3];
    for a in 0..3 {
        let base = itk_floor(ci[a]).max(0);
        d[a] = ci[a] - base as f64;
        b[a] = (base as usize).min(v.size[a] - 1);
        has[a] = d[a] > 0.0 && b[a] + 1 < v.size[a];
    }
    let base = (b[0] * v.size[1] + b[1]) * v.size[2] + b[2];
    let step = [v.size[1] * v.size[2], v.size[2], 1];
    debug_assert!(base < v.data.len());
    let g = |di: usize, dj: usize, dk: usize| -> f64 {
        // SAFETY: `b < size` on every axis, and a `+ 1` is taken only where `has` holds, i.e.
        // `b + 1 < size`, so the index is inside the volume.
        unsafe {
            *v.data
                .get_unchecked(base + di * step[0] + dj * step[1] + dk * step[2])
        }
        .to_f64()
    };
    let lerp = |a: f64, b: f64, t: f64| a + (b - a) * t;
    let x = |dj: usize, dk: usize| {
        if has[0] {
            lerp(g(0, dj, dk), g(1, dj, dk), d[0])
        } else {
            g(0, dj, dk)
        }
    };
    let y = |dk: usize| {
        if has[1] {
            lerp(x(0, dk), x(1, dk), d[1])
        } else {
            x(0, dk)
        }
    };
    if has[2] { lerp(y(0), y(1), d[2]) } else { y(0) }
}

/// Mirror an index into `[0, n)`: ITK's mirror step is numpy's `reflect` (`kernels/tests_boundary.rs`).
#[inline]
fn mirror(i: i64, n: usize) -> usize {
    reflect_index(i as isize, n) as usize
}

/// ITK's order-3 weights and mirrored support for one axis.
#[inline]
fn support(x: f64, n: usize) -> ([f64; 4], [usize; 4]) {
    let start = (x as f32).floor() as i64 - 1;
    let w = x - (start + 1) as f64;
    let w3 = (1.0 / 6.0) * w * w * w;
    let w0 = (1.0 / 6.0) + 0.5 * w * (w - 1.0) - w3;
    let w2 = w + w0 - 2.0 * w3;
    let w1 = 1.0 - w0 - w2 - w3;
    let idx = [0, 1, 2, 3].map(|k| mirror(start + k, n));
    ([w0, w1, w2, w3], idx)
}

/// ITK's cubic B-spline value from the coefficient volume `c`; `ci` must be inside the buffer.
#[inline]
pub fn bspline(c: &Vol<'_, f64>, ci: [f64; 3]) -> f64 {
    let (w0, i0) = support(ci[0], c.size[0]);
    let (w1, i1) = support(ci[1], c.size[1]);
    let (w2, i2) = support(ci[2], c.size[2]);
    let mut acc = 0.0;
    for p2 in 0..4 {
        for p1 in 0..4 {
            for p0 in 0..4 {
                let w = 1.0 * w0[p0] * w1[p1] * w2[p2];
                acc += w * c.at(i0[p0], i1[p1], i2[p2]);
            }
        }
    }
    acc
}
