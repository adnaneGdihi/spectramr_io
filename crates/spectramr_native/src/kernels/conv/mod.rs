//! Separable correlation with `scipy.ndimage` semantics: `correlate1d` and `gaussian_filter`.
//! ITK's recursive Gaussian, a different filter, is `recursive`.
//!
//! Owner: `data/volumes/noise.py::blur` (Blur, RandomBlur), `ndi.gaussian_filter(data, std_voxel)`
//! on one 3-D channel with the defaults `mode="reflect"`, `truncate=4.0`, `order=0`; `std_voxel`
//! is the std in mm divided by the spacing (the caller divides; this kernel takes voxels).
//! Semantics reproduced from scipy 1.17 (`_filters.py`, `ni_filters.c`, `ni_support.c`):
//! - radius `int(truncate * sigma + 0.5)`; an axis with `sigma <= 1e-15` is skipped;
//! - weights `exp(-0.5 / sigma^2 * x^2) / sum`, the sum in NumPy's pairwise order;
//! - axes in order 0, 1, ...; each pass reads the previous pass's output **in the array dtype**
//!   (float32 intermediates for float32 data), and accumulates a line in float64 as
//!   `NI_Correlate1D` does: `x[0] w[0]` then `(x[-j] + x[j]) w[j]` from the outermost tap inward
//!   for a symmetric kernel, `(x[-j] - x[j]) w[j]` for an antisymmetric one, else in order;
//! - boundaries `reflect`, `mirror`, `nearest`, `wrap`, `constant` built by running
//!   `NI_ExtendLine`'s own loops on indices, so a radius longer than the line (a depth-1 slice)
//!   extends exactly as scipy does.
//!
//! Equivalence: with weights injected from NumPy, bitwise (tested). With the weights computed
//! here (libm `exp`), NumPy's own SIMD `exp` (AVX-512 build) differs by one ulp on about 5% of
//! taps, so the result is allclose; measured error in `native/README.md`. On a CPU where NumPy
//! falls back to libm the weights are identical too.
//! Parallel over bundles of lines (`lines.rs`), bitwise independent of the thread count.
//! Peak memory: `out + threads * 16 * (n + 2 r) * 8` bytes. Only `origin = 0` is provided.

use super::super::core::error::{Error, Result};
mod boundary;
pub mod lines;
pub mod recursive;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_recursive;

use super::super::core::{scoped_par, shape};
use super::math::Real;
pub use boundary::{ExtendMode, extension, mode_of};
use lines::{Geom, LANES, for_each_line};
use multiversion::multiversion;

/// NumPy's pairwise sum (`pairwise_sum`, unroll 8, block 128) in the element type, as its
/// float32 and float64 `add.reduce` loops accumulate.
pub fn pairwise_sum<T: Real>(a: &[T]) -> T {
    let n = a.len();
    if n < 8 {
        return a.iter().fold(T::ZERO, |s, &v| s + v);
    }
    if n <= 128 {
        let mut r = [T::ZERO; 8];
        r.copy_from_slice(&a[..8]);
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] = r[j] + a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        for &v in &a[i..] {
            res = res + v;
        }
        return res;
    }
    let n2 = n / 2 - (n / 2) % 8;
    pairwise_sum(&a[..n2]) + pairwise_sum(&a[n2..])
}

/// scipy's `_gaussian_kernel1d(sigma, 0, int(truncate * sigma + 0.5))`.
pub fn gaussian_weights(sigma: f64, truncate: f64) -> Result<Vec<f64>> {
    if !(sigma.is_finite() && sigma >= 0.0 && truncate.is_finite() && truncate >= 0.0) {
        return Err(Error::Value(format!(
            "sigma {sigma} and truncate {truncate} must be finite and >= 0"
        )));
    }
    let r = (truncate * sigma + 0.5) as i64;
    if r > 1 << 20 {
        return Err(Error::Value(format!("kernel radius {r} is too large")));
    }
    let c = -0.5 / (sigma * sigma);
    let phi: Vec<f64> = (-r..=r).map(|x| (c * (x * x) as f64).exp()).collect();
    let s = pairwise_sum(&phi);
    Ok(phi.iter().map(|v| v / s).collect())
}

/// `ndi.correlate1d(src, weights, axis, mode=mode, origin=0)` into `dst` (in place when `src` is None).
pub fn correlate1d_threads<T: Real>(
    src: Option<&[T]>,
    dst: &mut [T],
    shape: &[usize],
    axis: usize,
    weights: &[f64],
    mode: ExtendMode,
    threads: usize,
) -> Result<()> {
    check(shape, dst.len(), src.map(<[T]>::len))?;
    if axis >= shape.len() || weights.is_empty() {
        return Err(Error::Value(format!(
            "axis {axis} out of range or empty weights"
        )));
    }
    let (len, s1) = (weights.len(), weights.len() / 2);
    let s2 = len - s1 - 1;
    let sym = symmetry(weights);
    let g = Geom::of(shape, axis);
    let ext = extension(g.n, s1, s2, mode);
    let cval = if let ExtendMode::Constant(c) = mode {
        c
    } else {
        0.0
    };
    for_each_line(src, dst, g, (s1, s2), threads, |tile, lanes, out| {
        for (p, e) in ext.iter().enumerate() {
            if p >= s1 && p < s1 + g.n {
                continue;
            }
            for lane in 0..lanes {
                tile[p * lanes + lane] = match e {
                    Some(i) => tile[(s1 + i) * lanes + lane],
                    None => cval,
                };
            }
        }
        correlate_tile(tile, lanes, out, g.n, weights, s1, sym);
    });
    Ok(())
}

/// scipy's symmetry test: 1 symmetric, -1 antisymmetric, 0 neither (odd lengths only).
fn symmetry(w: &[f64]) -> i32 {
    let (n, s1) = (w.len(), w.len() / 2);
    if n % 2 == 0 {
        return 0;
    }
    if (1..=s1).all(|i| (w[s1 + i] - w[s1 - i]).abs() <= f64::EPSILON) {
        return 1;
    }
    if (1..=s1).all(|i| (w[s1 + i] + w[s1 - i]).abs() <= f64::EPSILON) {
        return -1;
    }
    0
}

/// `NI_Correlate1D`'s three loops over each lane, centre at tile row `l + s1`.
fn correlate_tile(
    t: &[f64],
    lanes: usize,
    out: &mut [f64],
    n: usize,
    w: &[f64],
    s1: usize,
    sym: i32,
) {
    let s2 = w.len() - s1 - 1;
    if lanes == LANES {
        let (t, _) = t.as_chunks::<LANES>();
        let (o, _) = out.as_chunks_mut::<LANES>();
        return correlate_full(t, &mut o[..n], w, s1, sym);
    }
    for l in 0..n {
        let c = l + s1;
        let o = &mut out[l * lanes..(l + 1) * lanes];
        if sym != 0 {
            for (lane, v) in o.iter_mut().enumerate() {
                *v = t[c * lanes + lane] * w[s1];
            }
            for j in (1..=s1).rev() {
                let (wj, lo, hi) = (w[s1 - j], (c - j) * lanes, (c + j) * lanes);
                for (lane, v) in o.iter_mut().enumerate() {
                    let pair = if sym > 0 {
                        t[lo + lane] + t[hi + lane]
                    } else {
                        t[lo + lane] - t[hi + lane]
                    };
                    *v += pair * wj;
                }
            }
        } else {
            for (lane, v) in o.iter_mut().enumerate() {
                *v = t[(c + s2) * lanes + lane] * w[s1 + s2];
            }
            for (k, &wk) in w[..s1 + s2].iter().enumerate() {
                let row = (c - s1 + k) * lanes;
                for (lane, v) in o.iter_mut().enumerate() {
                    *v += t[row + lane] * wk;
                }
            }
        }
    }
}

/// [`correlate_tile`] on a full bundle: the same operations in the same order on fixed-width rows,
/// so each tap is one vector multiply and add per lane group.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn correlate_full(t: &[[f64; LANES]], out: &mut [[f64; LANES]], w: &[f64], s1: usize, sym: i32) {
    let s2 = w.len() - s1 - 1;
    match sym {
        1 => rows(out, s1, |o, c| {
            let mut acc = mul(&t[c], w[s1]);
            for j in (1..=s1).rev() {
                let (lo, hi) = (&t[c - j], &t[c + j]);
                for k in 0..LANES {
                    acc[k] += (lo[k] + hi[k]) * w[s1 - j];
                }
            }
            *o = acc;
        }),
        -1 => rows(out, s1, |o, c| {
            let mut acc = mul(&t[c], w[s1]);
            for j in (1..=s1).rev() {
                let (lo, hi) = (&t[c - j], &t[c + j]);
                for k in 0..LANES {
                    acc[k] += (lo[k] - hi[k]) * w[s1 - j];
                }
            }
            *o = acc;
        }),
        _ => rows(out, s1, |o, c| {
            let mut acc = mul(&t[c + s2], w[s1 + s2]);
            for (i, &wk) in w[..s1 + s2].iter().enumerate() {
                let r = &t[c - s1 + i];
                for k in 0..LANES {
                    acc[k] += r[k] * wk;
                }
            }
            *o = acc;
        }),
    }
}

#[inline(always)]
fn mul(r: &[f64; LANES], w: f64) -> [f64; LANES] {
    r.map(|v| v * w)
}

#[inline(always)]
fn rows(out: &mut [[f64; LANES]], s1: usize, f: impl Fn(&mut [f64; LANES], usize)) {
    for (l, o) in out.iter_mut().enumerate() {
        f(o, l + s1);
    }
}

/// `ndi.gaussian_filter(src, sigmas, mode=mode, truncate=truncate)` into `dst`, on `threads`.
pub fn gaussian_filter_threads<T: Real>(
    src: &[T],
    dst: &mut [T],
    shape: &[usize],
    sigmas: &[f64],
    truncate: f64,
    mode: ExtendMode,
    threads: usize,
) -> Result<()> {
    check(shape, dst.len(), Some(src.len()))?;
    if sigmas.len() != shape.len() {
        return Err(Error::Value(format!(
            "{} sigmas for {} axes",
            sigmas.len(),
            shape.len()
        )));
    }
    let mut first = true;
    for (axis, &s) in sigmas.iter().enumerate() {
        let w = gaussian_weights(s, truncate)?;
        if s <= 1e-15 {
            continue;
        }
        let from = if first { Some(src) } else { None };
        correlate1d_threads(from, dst, shape, axis, &w, mode, threads)?;
        first = false;
    }
    if first {
        dst.copy_from_slice(src);
    }
    Ok(())
}

/// [`gaussian_filter_threads`] on the library's thread count.
pub fn gaussian_filter_into<T: Real>(
    src: &[T],
    dst: &mut [T],
    shape: &[usize],
    sigmas: &[f64],
    truncate: f64,
    mode: ExtendMode,
) -> Result<()> {
    let t = scoped_par::threads()?;
    gaussian_filter_threads(src, dst, shape, sigmas, truncate, mode, t)
}

fn check(shape: &[usize], len: usize, src: Option<usize>) -> Result<()> {
    let total = shape::count(shape);
    match total {
        Some(t) if t == len && src.is_none_or(|s| s == len) => Ok(()),
        _ => Err(Error::Value(format!(
            "shape {shape:?} does not match buffers of {len} and {src:?} elements"
        ))),
    }
}
