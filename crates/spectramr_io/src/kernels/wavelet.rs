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
//! Float32 sums in tap order, no FMA, `T` samples at a time in registers (`wavelet_lines.rs`); the CUDA kernel (`backend/cuda/solvers/kernels.cu`) adds in
//! the same order. `haar` gives [`super::haar::plane`]'s values (tested). Scratch: one plane.

use self::lines::Level;
use crate::core::error::{Error, Result};
use num_complex::Complex;

#[path = "wavelet_lines.rs"]
mod lines;

type C32 = Complex<f32>;

/// Threads for a level of this many bytes: waking the team costs more than a small level.
fn threads_for(bytes: usize, threads: usize) -> usize {
    threads.min(bytes >> 15).max(1)
}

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

/// `dec_lo` of `name` in float64.
pub fn analysis_low(name: &str) -> Result<&'static [f64]> {
    let found = FILTERS.iter().find(|f| f.0 == name).map(|f| f.1);
    found.ok_or_else(|| {
        Error::Value(format!(
            "unknown wavelet {name:?}; the orthonormal filters are {:?}",
            names()
        ))
    })
}

impl Bank {
    pub fn new(name: &str, levels: usize) -> Result<Self> {
        let dec = analysis_low(name)?;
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

    /// `Psi x` of an `h x w` plane in place, or `Psi^H x` when `inverse`, on at most `threads`
    /// threads, whose number does not change a bit. `tmp` holds a plane.
    pub fn plane(
        &self,
        x: &mut [C32],
        (h, w): (usize, usize),
        inverse: bool,
        tmp: &mut [C32],
        threads: usize,
    ) {
        for l in 0..self.levels {
            let l = if inverse { self.levels - 1 - l } else { l };
            let level = Level {
                bank: self,
                rows: h >> l,
                cols: w >> l,
                stride: w,
                inverse,
            };
            let t = threads_for(size_of::<C32>() * level.rows * level.cols, threads);
            let (first, second) = (inverse, !inverse);
            level.pass(x, tmp, first, t);
            level.pass(tmp, x, second, t);
        }
    }
}

/// The first tap and the coefficient index of synthesis output `j`: tap `t0 + 2 s` meets
/// coefficient `(k - s) mod half`.
fn synth_at(j: usize, taps: usize, half: usize) -> (usize, usize) {
    let u = j + taps / 2 - 1;
    (u % 2, (u / 2) % half)
}

#[cfg(test)]
#[path = "tests_wavelet.rs"]
mod tests;
