//! The orthonormal periodised 2-D wavelet transform of complex64 planes, the owner of what
//! `physics/wavelet_ops.py::OrthogonalWavelet2D` computes: pywt's `mode="periodization"`
//! coefficients in the image-shaped layout (after `J` levels the coarse band is the top-left
//! `H/2^J x W/2^J` block and every other entry is a detail).
//!
//! With `low` the reversed `dec_lo`, `high[t] = (-1)^t dec_lo[t]` and `T` taps, one level along an
//! axis of even length `n` is `lo_k = sum_t low[t] x[(2k + t + 1 - T/2) mod n]`, `hi_k` the same
//! with `high`, written `[lo, hi]`. The bank is orthonormal, so the inverse is the transpose. A
//! level runs along H then W (the inverse: W then H, levels reversed).
//!
//! Float32 sums in tap order, no FMA; the CUDA kernel (`backend/cuda/solvers/kernels.cu`) adds in
//! the same order. `haar` gives [`super::haar::plane`]'s values (tested). Scratch: one plane.

use crate::core::error::{Error, Result};
use multiversion::multiversion;
use num_complex::Complex;

type C32 = Complex<f32>;

/// `dec_lo` by name (`pywt.Wavelet(name).dec_lo`).
const FILTERS: &[(&str, &[f64])] = &[
    (
        "haar",
        &[
            std::f64::consts::FRAC_1_SQRT_2,
            std::f64::consts::FRAC_1_SQRT_2,
        ],
    ),
    (
        "db2",
        &[
            -0.129_409_522_551_260_37,
            0.224_143_868_042_013_4,
            0.836_516_303_737_807_9,
            0.482_962_913_144_534_16,
        ],
    ),
    (
        "db4",
        &[
            -0.010_597_401_785_069_032,
            0.032_883_011_666_885_2,
            0.030_841_381_835_560_764,
            -0.187_034_811_719_093_09,
            -0.027_983_769_416_859_854,
            0.630_880_767_929_858_9,
            0.714_846_570_552_915_7,
            0.230_377_813_308_896_5,
        ],
    ),
];

/// A filter bank and its level count.
#[derive(Clone, Debug, PartialEq)]
pub struct Bank {
    low: Vec<f32>,
    high: Vec<f32>,
    pub levels: usize,
}

/// The wavelet names [`Bank::new`] takes.
pub fn names() -> Vec<&'static str> {
    FILTERS.iter().map(|f| f.0).collect()
}

impl Bank {
    pub fn new(name: &str, levels: usize) -> Result<Self> {
        let Some((_, dec)) = FILTERS.iter().find(|f| f.0 == name) else {
            return Err(Error::Value(format!(
                "unknown wavelet {name:?}; the orthonormal filters are {:?}",
                names()
            )));
        };
        if levels == 0 {
            return Err(Error::Value("wavelet levels must be at least 1".into()));
        }
        let sign = |t: usize| if t.is_multiple_of(2) { 1.0 } else { -1.0 };
        Ok(Bank {
            low: dec.iter().rev().map(|&v| v as f32).collect(),
            high: (dec.iter().enumerate())
                .map(|(t, v)| (sign(t) * v) as f32)
                .collect(),
            levels,
        })
    }

    /// The low taps, then the high ones.
    pub fn taps(&self) -> Vec<f32> {
        [&self.low[..], &self.high[..]].concat()
    }

    /// Taps of one filter.
    pub fn len(&self) -> usize {
        self.low.len()
    }

    pub fn is_empty(&self) -> bool {
        self.low.is_empty()
    }

    /// The coarse band of an `h x w` plane; refuses a plane the levels do not divide.
    pub fn coarse(&self, h: usize, w: usize) -> Result<(usize, usize)> {
        let step = u32::try_from(self.levels)
            .ok()
            .and_then(|l| 1usize.checked_shl(l))
            .unwrap_or(usize::MAX);
        if h == 0 || w == 0 || !h.is_multiple_of(step) || !w.is_multiple_of(step) {
            return Err(Error::Value(format!(
                "{} wavelet levels need H and W divisible by {step}, got {h}x{w}, which admits \
                 at most {}",
                self.levels,
                (h | w).trailing_zeros().min(usize::BITS - 1)
            )));
        }
        Ok((h / step, w / step))
    }

    /// `Psi x` of an `h x w` plane in place, or `Psi^H x` when `inverse`. `tmp` holds a plane.
    pub fn plane(&self, x: &mut [C32], (h, w): (usize, usize), inverse: bool, tmp: &mut [C32]) {
        let mut line = vec![C32::default(); w + self.len()];
        for l in 0..self.levels {
            let l = if inverse { self.levels - 1 - l } else { l };
            let (rows, cols) = (h >> l, w >> l);
            if inverse {
                self.cols(x, tmp, (rows, cols), w, true, &mut line);
                self.rows(tmp, x, (rows, cols), w, true);
            } else {
                self.rows(x, tmp, (rows, cols), w, false);
                self.cols(tmp, x, (rows, cols), w, false, &mut line);
            }
        }
    }

    /// One level down the columns of the `rows x cols` block, `src` to `dst`.
    fn rows(
        &self,
        src: &[C32],
        dst: &mut [C32],
        (rows, cols): (usize, usize),
        stride: usize,
        inverse: bool,
    ) {
        let (half, taps) = (rows / 2, self.len());
        let row = |r: usize| &src[r * stride..][..cols];
        for (j, out) in dst.chunks_mut(stride).take(rows).enumerate() {
            let out = &mut out[..cols];
            out.fill(C32::default());
            if inverse {
                let (t0, k) = synth_at(j, taps, half);
                for s in 0..taps / 2 {
                    let (t, k) = (t0 + 2 * s, (k + half * taps - s) % half);
                    add(out, row(k), self.low[t]);
                    add(out, row(half + k), self.high[t]);
                }
            } else {
                let f = if j < half { &self.low } else { &self.high };
                for (t, &c) in f.iter().enumerate() {
                    add(
                        out,
                        row((2 * (j % half) + t + rows * taps + 1 - taps / 2) % rows),
                        c,
                    );
                }
            }
        }
    }

    /// One level along the rows of the `rows x cols` block, `src` to `dst`; `line` holds a row and
    /// its wrapped border.
    fn cols(
        &self,
        src: &[C32],
        dst: &mut [C32],
        (rows, cols): (usize, usize),
        stride: usize,
        inverse: bool,
        line: &mut [C32],
    ) {
        let (half, taps) = (cols / 2, self.len());
        for (from, to) in src.chunks(stride).zip(dst.chunks_mut(stride)).take(rows) {
            let to = &mut to[..cols];
            if inverse {
                for (j, o) in to.iter_mut().enumerate() {
                    let (t0, k) = synth_at(j, taps, half);
                    let mut acc = C32::default();
                    for s in 0..taps / 2 {
                        let (t, k) = (t0 + 2 * s, wrapped(k, s, half));
                        acc += from[k] * self.low[t];
                        acc += from[half + k] * self.high[t];
                    }
                    *o = acc;
                }
                continue;
            }
            let lead = taps / 2 - 1;
            for (i, v) in line[..cols + taps].iter_mut().enumerate() {
                *v = from[(i + cols * taps - lead) % cols];
            }
            let (lo, hi) = to.split_at_mut(half);
            analyse(&line[..cols + taps], &self.low, lo);
            analyse(&line[..cols + taps], &self.high, hi);
        }
    }
}

/// The first tap and the coefficient index of synthesis output `j`: tap `t0 + 2 s` meets
/// coefficient `(k - s) mod half`.
fn synth_at(j: usize, taps: usize, half: usize) -> (usize, usize) {
    let u = j + taps / 2 - 1;
    (u % 2, (u / 2) % half)
}

/// `(k - s) mod half` by addition: the wrap is rare and a division is not cheap.
#[inline(always)]
fn wrapped(k: usize, s: usize, half: usize) -> usize {
    let mut k = k;
    while k < s {
        k += half;
    }
    k - s
}

/// `o += x c`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn add(o: &mut [C32], x: &[C32], c: f32) {
    for (o, x) in o.iter_mut().zip(x) {
        o.re += x.re * c;
        o.im += x.im * c;
    }
}

/// `o[k] = sum_t f[t] line[2 k + t]`.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn analyse(line: &[C32], f: &[f32], o: &mut [C32]) {
    for (k, o) in o.iter_mut().enumerate() {
        let mut acc = C32::default();
        for (x, &c) in line[2 * k..2 * k + f.len()].iter().zip(f) {
            acc.re += x.re * c;
            acc.im += x.im * c;
        }
        *o = acc;
    }
}

#[cfg(test)]
#[path = "tests_wavelet.rs"]
mod tests;
