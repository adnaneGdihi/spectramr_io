//! `Affine`'s `default_pad_value="mean"` / `"otsu"`: `affine.py::get_borders_mean` on one channel.
//!
//! The six faces are read from SimpleITK's `(Z, Y, X)` array view in the owner's order and
//! concatenated. `numpy_mean` is numpy's `flat.mean()`: `kernels::conv::pairwise_sum`
//! in float32 for float32 data, in float64 otherwise (integer sums are exact there), divided by
//! the count. `otsu` keeps the values below `OtsuThresholdImageFilter`'s threshold and takes their
//! mean when any is non-zero, else the mean of all: ITK's 128-bin histogram over
//! `[min, max + (max - min) / 128 / 100]` with bin edges `lower + j * (float)(upper - lower) / 128`,
//! the first strict maximum of the between-class variance, and the threshold the upper edge of
//! that bin, cast to the image's pixel type.

use super::super::core::error::{Error, Result};
use super::super::kernels::conv::pairwise_sum;

/// How numpy and ITK hold the channel the faces come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    F32,
    F64,
    Int,
}

const BINS: usize = 128;
const MARGINAL_SCALE: f64 = 100.0;

/// The six faces of an `(X, Y, Z)` C-contiguous channel, in `get_borders_mean`'s order.
pub fn borders<T: Copy>(ch: &[T], size: [usize; 3]) -> Vec<T> {
    let [nx, ny, nz] = size;
    let at = |x: usize, y: usize, z: usize| ch[(x * ny + y) * nz + z];
    let mut out = Vec::with_capacity(2 * (nx * ny + nx * nz + ny * nz));
    for z in [0, nz - 1] {
        for y in 0..ny {
            out.extend((0..nx).map(|x| at(x, y, z)));
        }
    }
    for y in [0, ny - 1] {
        for z in 0..nz {
            out.extend((0..nx).map(|x| at(x, y, z)));
        }
    }
    for x in [0, nx - 1] {
        for z in 0..nz {
            out.extend((0..ny).map(|y| at(x, y, z)));
        }
    }
    out
}

/// NumPy's `mean` in the source dtype, not `reduce::mean`'s float64 accumulation.
fn numpy_mean(v: &[f64], src: Source) -> f64 {
    if src == Source::F32 {
        let f: Vec<f32> = v.iter().map(|&x| x as f32).collect();
        return f64::from(pairwise_sum(&f) / f.len() as f32);
    }
    pairwise_sum(v) / v.len() as f64
}

/// `get_borders_mean(image, filter_otsu)` of the faces `flat` (as float64).
pub fn borders_mean(flat: &[f64], src: Source, otsu: bool) -> Result<f64> {
    if flat.is_empty() {
        return Err(Error::Value(
            "an image without voxels has no borders".into(),
        ));
    }
    if !otsu {
        return Ok(numpy_mean(flat, src));
    }
    let t = otsu_threshold(flat, src)?;
    let below: Vec<f64> = flat.iter().copied().filter(|&v| v < t).collect();
    Ok(if below.iter().any(|&v| v != 0.0) {
        numpy_mean(&below, src)
    } else {
        numpy_mean(flat, src)
    })
}

/// ITK's `OtsuThresholdImageFilter` threshold (128 bins) of `v`.
fn otsu_threshold(v: &[f64], src: Source) -> Result<f64> {
    let (lo, hi) = v
        .iter()
        .fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &x| {
            (a.min(x), b.max(x))
        });
    if !(lo.is_finite() && hi.is_finite()) {
        return Err(Error::Value("Otsu threshold of non-finite values".into()));
    }
    let upper = hi + (hi - lo) / BINS as f64 / MARGINAL_SCALE;
    let interval = f64::from((upper - lo) as f32) / BINS as f64;
    let edge = |j: usize| lo + j as f32 as f64 * interval;
    let inner: Vec<f64> = (1..BINS).map(edge).collect();
    let mut freq = [0f64; BINS];
    for &x in v {
        if x >= upper {
            continue; // clipped at the end, as ITK's histogram does
        }
        freq[inner.partition_point(|&e| e <= x)] += 1.0;
    }
    let total: f64 = freq.iter().sum();
    if total == 0.0 {
        return Err(Error::Value(
            "Otsu threshold: the histogram of the borders is empty (constant borders)".into(),
        ));
    }
    let max = |j: usize| if j + 1 == BINS { upper } else { edge(j + 1) };
    let mid = |j: usize| (edge(j) + max(j)) / 2.0;
    let global: f64 = (0..BINS).map(|j| mid(j) * freq[j]).sum::<f64>() / total;
    let (mut w0, mut s0) = (0.0, 0.0);
    let mut best = (f64::NEG_INFINITY, 0usize);
    for (k, &f) in freq.iter().enumerate().take(BINS - 1) {
        w0 += f;
        s0 += mid(k) * f;
        let w1 = total - w0;
        let m0 = if w0 > 0.0 { s0 / w0 } else { 0.0 };
        let m1 = if w1 > 0.0 {
            (global * total - s0) / w1
        } else {
            0.0
        };
        let var = (w0 * m0 * m0 + w1 * m1 * m1) / total;
        if var > best.0 {
            best = (var, k);
        }
    }
    let t = max(best.1);
    Ok(match src {
        Source::F32 => f64::from(t as f32),
        Source::F64 => t,
        Source::Int => t.trunc(),
    })
}
