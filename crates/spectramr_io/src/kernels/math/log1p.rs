//! `log1p` computed in this crate, never taken from the host libm (DR, cause 2).
//!
//! - `log1pf`: `libm::log1p` in float64, rounded once to float32. That rounding is correct unless
//!   the float64 value lies within 4 of its ulps of a float32 midpoint (`log1pf_near`); those
//!   inputs that it misrounds are corrected from `FIX`. Correctly rounded for every float32 input:
//!   `log1pf_rounding_is_safe_for_every_float32` (run by hand, `--ignored`) lists every near input
//!   and checks each against values computed in 300-bit arithmetic outside the crate.
//! - `log1p` (float64): `super::log1p64`, CORE-MATH's correctly rounded `log1p` ported to Rust.

pub fn log1pf(x: f32) -> f32 {
    let y = libm::log1p(f64::from(x));
    if log1pf_near(y)
        && let Ok(i) = FIX.binary_search_by_key(&x.to_bits(), |&(k, _)| k)
    {
        return f32::from_bits(FIX[i].1);
    }
    y as f32
}

/// `dst[i] = log1pf(src[i])` over `min(len)` elements: `log1p_avx2` on AVX2 + FMA, bit for bit.
pub fn log1pf_row(src: &[f32], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 and FMA were just detected.
        return unsafe { super::log1p_avx2::log1p(src, dst) };
    }
    for (o, &x) in dst.iter_mut().zip(src) {
        *o = log1pf(x);
    }
}

pub use super::log1p64::log1p;

/// Whether `y` (`libm::log1p` of a float32, within 1 float64 ulp of exact) is too close to a
/// float32 midpoint for its rounding to be proven: the 29 bits float32 drops are within 4 of the
/// midpoint pattern. Outside the normal float32 range the rounding needs no check: a smaller `y`
/// equals its input `x` (`x^2 / 2` is below an ulp of it), and `y` never exceeds 89.
#[inline]
pub(super) fn log1pf_near(y: f64) -> bool {
    let low = (y.to_bits() & ((1 << 29) - 1)) as i64;
    (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&y.abs())
        && (low - (1 << 28)).abs() <= 4
}

/// The float32 inputs whose `log1pf_near` rounding is wrong, sorted by bits: (input, correct).
/// Nine of the 29 near inputs; the exhaustive test checks them against `LOG1PF_NEAR`.
const FIX: &[(u32, u32)] = &[
    (0x3540_0003, 0x353f_ffff),
    (0x3710_001b, 0x370f_fff3),
    (0x3efd_81ad, 0x3ecd_eee1),
    (0x4107_8feb, 0x400f_e5e7),
    (0x65d8_90d3, 0x4254_d1f9),
    (0x6f31_a8ec, 0x4284_5a89),
    (0xb53f_fffd, 0xb540_0001),
    (0xb70f_ffe5, 0xb710_000d),
    (0xbb0e_c8c4, 0xbb0e_f0a5),
];
