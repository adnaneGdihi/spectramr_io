//! ITK's recursive (Deriche IIR) Gaussian: `SmoothingRecursiveGaussianImageFilter`, the smoothing
//! of `Resample(antialias=True)` (`data/volumes/resample.py::_smooth`). A different filter from
//! the truncated FIR of `gaussian_filter` in this module, not an approximation of it.
//!
//! Reproduced from ITK 5.4 (`itkRecursiveGaussianImageFilter.hxx`, zero order, no scale
//! normalisation; `itkRecursiveSeparableImageFilter.hxx::FilterDataArray`;
//! `itkSmoothingRecursiveGaussianImageFilter.hxx`):
//! - coefficients in float64 from `sigma / spacing` with libm `sin`, `cos`, `exp`, in ITK's
//!   statement order;
//! - each line in float64, causal then anti-causal pass, borders extended by the edge value
//!   through the `BN`/`BM` coefficients, sums left to right as `MathEMAMAMAM`/`MathSMAMAMAM`;
//! - passes along ITK directions 2, 0, 1 (array axes of an `(X, Y, Z)` buffer), the first read
//!   from the source type as float64, every pass stored as float32;
//! - every axis must hold at least 4 voxels (ITK raises otherwise).
//!
//! Equivalence: bitwise against SimpleITK 2.5 (`tests/unit/data/plane`). Parallel over bundles of
//! lines, bitwise independent of the thread count. Peak memory: `dst` plus the line tiles.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::shape::count;
use super::super::math::Real;
use super::lines::{Geom, LANES, for_each_line};

/// The causal (`n`), anti-causal (`m`), feedback (`d`) and border (`bn`, `bm`) coefficients.
#[derive(Clone, Copy, Debug)]
pub struct RecursiveGaussian {
    n: [f64; 4],
    m: [f64; 4],
    d: [f64; 4],
    bn: [f64; 4],
    bm: [f64; 4],
}

impl RecursiveGaussian {
    /// `RecursiveGaussianImageFilter::SetUp(spacing)` for `sigma` in physical units.
    pub fn new(sigma: f64, spacing: f64) -> Result<Self> {
        if sigma.is_nan() || sigma <= 0.0 {
            return Err(Error::Runtime("Sigma must be greater than zero.".into()));
        }
        let spacing = spacing.abs();
        if spacing.is_nan() || spacing < 1e-8 {
            return Err(Error::Runtime(format!(
                "The spacing {spacing}is suspiciosly small in this image"
            )));
        }
        let sd = sigma / spacing;
        let (a1, b1, w1, l1) = (1.3530, 1.8151, 0.6681, -1.3932);
        let (a2, b2, w2, l2) = (-0.3531, 0.0902, 2.0787, -1.3732);
        let (cos1, cos2) = ((w1 / sd).cos(), (w2 / sd).cos());
        let (exp1, exp2) = ((l1 / sd).exp(), (l2 / sd).exp());
        let d4 = exp1 * exp1 * exp2 * exp2;
        let mut d3 = -2.0 * cos1 * exp1 * exp2 * exp2;
        d3 += -2.0 * cos2 * exp2 * exp1 * exp1;
        let mut d2 = 4.0 * cos2 * cos1 * exp1 * exp2;
        d2 += exp1 * exp1 + exp2 * exp2;
        let d1 = -2.0 * (exp2 * cos2 + exp1 * cos1);
        let sum_d = 1.0 + d1 + d2 + d3 + d4;
        let (sin1, sin2) = ((w1 / sd).sin(), (w2 / sd).sin());
        let mut n0 = a1 + a2;
        let mut n1 = exp2 * (b2 * sin2 - (a2 + 2.0 * a1) * cos2);
        n1 += exp1 * (b1 * sin1 - (a1 + 2.0 * a2) * cos1);
        let mut n2 = (a1 + a2) * cos2 * cos1;
        n2 -= b1 * cos2 * sin1 + b2 * cos1 * sin2;
        n2 *= 2.0 * exp1 * exp2;
        n2 += a2 * exp1 * exp1 + a1 * exp2 * exp2;
        let mut n3 = exp2 * exp1 * exp1 * (b2 * sin2 - a2 * cos2);
        n3 += exp1 * exp2 * exp2 * (b1 * sin1 - a1 * cos1);
        let alpha0 = 2.0 * (n0 + n1 + n2 + n3) / sum_d - n0;
        for v in [&mut n0, &mut n1, &mut n2, &mut n3] {
            *v *= 1.0 / alpha0;
        }
        let m = [n1 - d1 * n0, n2 - d2 * n0, n3 - d3 * n0, -d4 * n0];
        let sn = n0 + n1 + n2 + n3;
        let sm = m[0] + m[1] + m[2] + m[3];
        let d = [d1, d2, d3, d4];
        Ok(RecursiveGaussian {
            n: [n0, n1, n2, n3],
            m,
            d,
            bn: d.map(|di| di * sn / sum_d),
            bm: d.map(|di| di * sm / sum_d),
        })
    }

    /// The coefficients as the device line kernel reads them: `n`, `m`, `d`, `bn`, `bm`.
    pub fn table(&self) -> [f64; 20] {
        let mut t = [0.0; 20];
        for (i, c) in [self.n, self.m, self.d, self.bn, self.bm]
            .iter()
            .enumerate()
        {
            t[4 * i..4 * i + 4].copy_from_slice(c);
        }
        t
    }

    /// `FilterDataArray` on every lane of the `[n][lanes]` tile `x` into `out` (`n >= 4`).
    pub fn filter_tile(&self, x: &[f64], lanes: usize, out: &mut [f64], n: usize) {
        let ([n0, n1, n2, n3], [m1, m2, m3, m4]) = (self.n, self.m);
        let ([d1, d2, d3, d4], [bn1, bn2, bn3, bn4], [bm1, bm2, bm3, bm4]) =
            (self.d, self.bn, self.bm);
        let at = |i: usize, l: usize| x[i * lanes + l];
        for l in 0..lanes {
            let v = at(0, l);
            let o = |i: usize| i * lanes + l;
            out[o(0)] = v * n0 + v * n1 + v * n2 + v * n3;
            out[o(1)] = at(1, l) * n0 + v * n1 + v * n2 + v * n3;
            out[o(2)] = at(2, l) * n0 + at(1, l) * n1 + v * n2 + v * n3;
            out[o(3)] = at(3, l) * n0 + at(2, l) * n1 + at(1, l) * n2 + v * n3;
            out[o(0)] -= v * bn1 + v * bn2 + v * bn3 + v * bn4;
            out[o(1)] -= out[o(0)] * d1 + v * bn2 + v * bn3 + v * bn4;
            out[o(2)] -= out[o(1)] * d1 + out[o(0)] * d2 + v * bn3 + v * bn4;
            out[o(3)] -= out[o(2)] * d1 + out[o(1)] * d2 + out[o(0)] * d3 + v * bn4;
        }
        for i in 4..n {
            for l in 0..lanes {
                let o = |k: usize| k * lanes + l;
                let e = at(i, l) * n0 + at(i - 1, l) * n1 + at(i - 2, l) * n2 + at(i - 3, l) * n3;
                out[o(i)] = e
                    - (out[o(i - 1)] * d1
                        + out[o(i - 2)] * d2
                        + out[o(i - 3)] * d3
                        + out[o(i - 4)] * d4);
            }
        }
        // The anti-causal pass keeps its last four rows (`w[k]` is row `i + k`) and adds each
        // finished row into the causal result, as ITK's final `outs[i] += scratch2[i]`.
        let mut w = [[0f64; LANES]; 4];
        for l in 0..lanes {
            let v = at(n - 1, l);
            let mut s = [
                v * m1 + v * m2 + v * m3 + v * m4,
                at(n - 1, l) * m1 + v * m2 + v * m3 + v * m4,
                at(n - 2, l) * m1 + at(n - 1, l) * m2 + v * m3 + v * m4,
                at(n - 3, l) * m1 + at(n - 2, l) * m2 + at(n - 1, l) * m3 + v * m4,
            ];
            s[0] -= v * bm1 + v * bm2 + v * bm3 + v * bm4;
            s[1] -= s[0] * d1 + v * bm2 + v * bm3 + v * bm4;
            s[2] -= s[1] * d1 + s[0] * d2 + v * bm3 + v * bm4;
            s[3] -= s[2] * d1 + s[1] * d2 + s[0] * d3 + v * bm4;
            for (k, &sk) in s.iter().enumerate() {
                out[(n - 1 - k) * lanes + l] += sk;
            }
            (w[0][l], w[1][l], w[2][l], w[3][l]) = (s[3], s[2], s[1], s[0]);
        }
        for i in (1..n - 3).rev() {
            for l in 0..lanes {
                let e = at(i, l) * m1 + at(i + 1, l) * m2 + at(i + 2, l) * m3 + at(i + 3, l) * m4;
                let s = e - (w[0][l] * d1 + w[1][l] * d2 + w[2][l] * d3 + w[3][l] * d4);
                out[(i - 1) * lanes + l] += s;
                (w[3][l], w[2][l], w[1][l], w[0][l]) = (w[2][l], w[1][l], w[0][l], s);
            }
        }
    }
}

/// The axes of the three passes, in ITK's order.
pub const PASSES: [usize; 3] = [2, 0, 1];

/// ITK's refusal of an axis shorter than 4 voxels.
pub fn at_least_four(size: [usize; 3]) -> Result<()> {
    match size.iter().position(|&n| n < 4) {
        Some(d) => Err(Error::Runtime(format!(
            "The number of pixels along dimension {d} is less than 4. This filter requires a \
             minimum of four pixels along the dimension to be processed."
        ))),
        None => Ok(()),
    }
}

/// `SmoothingRecursiveGaussianImageFilter` with per-axis `sigma` (physical units, ITK's x, y, z
/// order) on one `(X, Y, Z)` channel `src` with `spacing`, into float32 `dst`.
pub fn smoothing_recursive_gaussian_threads<S: Real>(
    src: &[S],
    dst: &mut [f32],
    size: [usize; 3],
    spacing: [f64; 3],
    sigma: [f64; 3],
    threads: usize,
) -> Result<()> {
    let total = count(&size);
    if total != Some(src.len()) || src.len() != dst.len() {
        return Err(Error::Value(format!(
            "size {size:?} does not match buffers of {} and {} elements",
            src.len(),
            dst.len()
        )));
    }
    at_least_four(size)?;
    for (k, axis) in PASSES.into_iter().enumerate() {
        let f = RecursiveGaussian::new(sigma[axis], spacing[axis])?;
        let g = Geom::of(&size, axis);
        let op = |tile: &mut [f64], lanes: usize, out: &mut [f64]| {
            f.filter_tile(tile, lanes, out, g.n);
        };
        if k == 0 {
            for_each_line(Some(src), dst, g, (0, 0), threads, op);
        } else {
            for_each_line::<f32, f32>(None, dst, g, (0, 0), threads, op);
        }
    }
    Ok(())
}
