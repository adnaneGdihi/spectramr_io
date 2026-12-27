//! Array kernels of the data plane (SPEC-DATA-PLANE-001 §4 `kernels/math`), pure Rust on slices.
//!
//! - `gather`: the one separable index gather behind `pad` (crop, every pad mode, flip) and
//!   `crop_or_pad`; `permute`; `stack` (collate). Pure data movement: bitwise by construction.
//! - `elementwise`, `reduce`: float32 / float64 arithmetic; equivalence per op in each module.
//!
//! Every entry point has a `*_threads` form taking an explicit thread count (tests pin 1..7) and a
//! `*_into` form using `scoped_par::threads()`. Threads are scoped, never the global rayon pool,
//! so every kernel is fork-safe. Inputs are slices; outputs are caller-owned slices; no kernel
//! allocates more than its stated peak (in each module doc).

pub mod acos;
pub mod axis;
pub mod canon;
pub mod cat;
pub mod cmag;
pub(super) mod cmag_avx2;
pub mod coil_sum;
pub mod crop_or_pad;
pub mod cscale;
pub mod elem;
pub mod elementwise;
pub mod exact;
mod exact_check;
pub mod fill;
pub mod finite;
pub mod gather;
pub mod log1p;
pub mod log1p64;
mod log1p64_dd;
mod log1p64_tables;
pub(super) mod log1p_avx2;
pub mod pad;
pub mod pairs;
pub mod permute;
mod permute_blocks;
mod permute_pack;
pub mod phasor;
pub mod powpos;
mod powpos_tab;
pub mod reduce;
pub mod rician;
pub mod sign;
pub mod sincos;
pub mod stack;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests_box;
#[cfg(test)]
mod tests_cmag;
#[cfg(test)]
mod tests_cmag_stress;
#[cfg(test)]
mod tests_exact;
#[cfg(test)]
mod tests_exact_cases;
#[cfg(test)]
mod tests_gather_fold;
#[cfg(test)]
mod tests_log1p64;
#[cfg(test)]
mod tests_log1p64_cases;
#[cfg(test)]
mod tests_permute;
#[cfg(test)]
mod tests_permute_blocks;
#[cfg(test)]
mod tests_permute_pack;
#[cfg(test)]
mod tests_powfast;
#[cfg(test)]
mod tests_powpos;
#[cfg(test)]
mod tests_reduce;

use super::super::core::dtype::Sample;
use std::ops::{Add, Div, Mul, Sub};

/// float32 and float64, the two compute precisions.
pub trait Real:
    Sample
    + Send
    + Sync
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
    + 'static
{
    const ZERO: Self;
    const ONE: Self;
    const MAX: Self;
    const LOWEST: Self;
    const INFINITY: Self;
    const NEG_INFINITY: Self;
    const NAN: Self;
    fn from_f64(v: f64) -> Self;
    fn to_f64(self) -> f64;
    fn is_nan(self) -> bool;
    fn abs(self) -> Self;
    fn floor(self) -> Self;
    fn ceil(self) -> Self;
    /// The fused `self * a + b`.
    fn mul_add(self, a: Self, b: Self) -> Self;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln_1p(self) -> Self;
    fn exp_m1(self) -> Self;
    fn powf(self, e: Self) -> Self;
    /// torch's complex `abs`.
    fn hypot(a: Self, b: Self) -> Self;
    /// `dst[i] = src[i]^g`, the CPU gamma owner: `powf` with `g` in this type, and
    /// [`powpos::pow_row`] for float32.
    fn pow_row(src: &[Self], g: f64, dst: &mut [Self]) {
        let e = Self::from_f64(g);
        for (o, &x) in dst.iter_mut().zip(src) {
            *o = x.powf(e);
        }
    }
    /// `dst[i] = ln_1p(src[i])` over `min(len)` elements.
    fn ln_1ps(src: &[Self], dst: &mut [Self]) {
        for (o, &x) in dst.iter_mut().zip(src) {
            *o = x.ln_1p();
        }
    }
    /// `dst[i] = hypot(src[i])` over `min(len)` elements.
    fn magnitudes(src: &[num_complex::Complex<Self>], dst: &mut [Self]) {
        for (o, z) in dst.iter_mut().zip(src) {
            *o = Self::hypot(z.re, z.im);
        }
    }
}

macro_rules! real {
    ($t:ty) => {
        const ZERO: Self = 0.0;
        const ONE: Self = 1.0;
        const MAX: Self = <$t>::MAX;
        const LOWEST: Self = <$t>::MIN;
        const INFINITY: Self = <$t>::INFINITY;
        const NEG_INFINITY: Self = <$t>::NEG_INFINITY;
        const NAN: Self = <$t>::NAN;
        #[inline(always)]
        fn is_nan(self) -> bool {
            <$t>::is_nan(self)
        }
        #[inline(always)]
        fn abs(self) -> Self {
            <$t>::abs(self)
        }
        #[inline(always)]
        fn floor(self) -> Self {
            <$t>::floor(self)
        }
        #[inline(always)]
        fn ceil(self) -> Self {
            <$t>::ceil(self)
        }
        #[inline(always)]
        fn mul_add(self, a: Self, b: Self) -> Self {
            <$t>::mul_add(self, a, b)
        }
        #[inline(always)]
        fn sqrt(self) -> Self {
            <$t>::sqrt(self)
        }
        #[inline(always)]
        fn exp(self) -> Self {
            <$t>::exp(self)
        }
        #[inline(always)]
        fn exp_m1(self) -> Self {
            <$t>::exp_m1(self)
        }
        #[inline(always)]
        fn powf(self, e: Self) -> Self {
            <$t>::powf(self, e)
        }
    };
}

impl Real for f32 {
    real!(f32);
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v as f32
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        exact::log1pf(self)
    }
    #[inline(always)]
    fn hypot(a: f32, b: f32) -> f32 {
        exact::hypotf(a, b)
    }
    #[inline(always)]
    fn magnitudes(src: &[num_complex::Complex<f32>], dst: &mut [f32]) {
        cmag::magnitude_f32(src, dst)
    }
    #[inline(always)]
    fn ln_1ps(src: &[f32], dst: &mut [f32]) {
        log1p::log1pf_row(src, dst)
    }
    fn pow_row(src: &[f32], g: f64, dst: &mut [f32]) {
        powpos::pow_row(src, g as f32, dst)
    }
}

impl Real for f64 {
    real!(f64);
    #[inline(always)]
    fn from_f64(v: f64) -> Self {
        v
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn ln_1p(self) -> Self {
        exact::log1p(self)
    }
    #[inline(always)]
    fn hypot(a: f64, b: f64) -> f64 {
        exact::hypot(a, b)
    }
}

/// `g^e` by repeated multiplication from the left (`g g ... g`), torch's `pow` with a small
/// integer exponent in float32.
pub fn pow_int(g: f32, e: usize) -> f32 {
    match e {
        0 => 1.0,
        1 => g,
        2 => g * g,
        _ => (1..e).fold(g, |acc, _| acc * g),
    }
}
