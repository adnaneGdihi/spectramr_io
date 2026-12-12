//! `cmag::magnitude_f32` on AVX2 + FMA, eight elements per step, without a float64 square root.
//!
//! `d = re^2 + im^2` in float64 exactly as `hypotf` forms it. `1 / sqrt d` starts from the float32
//! `rsqrt` estimate (relative error <= 1.5 2^-12) and takes two float64 Newton steps, so
//! `r = d / sqrt d` is within 6.1e-14 relative (< 600 float64 ulp) of `hypotf`'s correctly rounded
//! `sqrt d`. A lane whose `r` lies more than 2048 float64 ulp from a float32 rounding midpoint
//! rounds as `hypotf`'s candidate does, and `hypotf` returns that candidate there (it is far past
//! its own 4-ulp guard). Every other lane (non-finite, `d` outside `[2^-100, 2^100]`, near a
//! midpoint) is masked and recomputed alone through the scalar `hypotf`, out of line. `d = 0` returns `+0`, as
//! `hypotf` does. So the output is `hypotf`'s bit for bit, whichever estimate the CPU gives.

#![cfg(target_arch = "x86_64")]

use super::exact::hypotf;
use num_complex::Complex;
use std::arch::x86_64::*;

/// `dst[i] = hypotf(src[i])` over `min(len)` elements.
///
/// # Safety
/// The CPU supports AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn magnitude(src: &[Complex<f32>], dst: &mut [f32]) {
    // SAFETY: the caller's contract.
    unsafe { magnitude_with::<false>(src, dst) }
}

/// [`magnitude`] with a `vsqrtpd` candidate in place of the `rsqrt` + Newton one; its kept lanes
/// are exactly `hypotf`'s own candidate under `hypotf`'s own 4-ulp guard.
///
/// # Safety
/// The CPU supports AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn magnitude_sqrt(src: &[Complex<f32>], dst: &mut [f32]) {
    // SAFETY: the caller's contract.
    unsafe { magnitude_with::<true>(src, dst) }
}

#[inline(always)]
unsafe fn magnitude_with<const SQRT: bool>(src: &[Complex<f32>], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let (p, q) = (src.as_ptr().cast::<f32>(), dst.as_mut_ptr());
    let mut i = 0;
    while i + 8 <= n {
        // SAFETY: elements i..i + 8 are in bounds of both slices.
        let ok = unsafe { eight::<SQRT>(p.add(2 * i), q.add(i)) };
        if ok != 0xFF {
            hard(&src[i..i + 8], &mut dst[i..i + 8], ok);
        }
        i += 8;
    }
    for k in i..n {
        dst[k] = hypotf(src[k].re, src[k].im);
    }
}

/// The lanes of one step whose bit in `ok` is clear, through the scalar `hypotf`, out of line.
#[cold]
#[inline(never)]
fn hard(src: &[Complex<f32>], dst: &mut [f32], ok: i32) {
    for (k, (z, d)) in src.iter().zip(dst.iter_mut()).enumerate() {
        if ok & (1 << k) == 0 {
            *d = hypotf(z.re, z.im);
        }
    }
}

/// Eight magnitudes from `p` (16 floats) to `q` (8 floats), and the mask of lanes equal to `hypotf`.
#[inline(always)]
unsafe fn eight<const SQRT: bool>(p: *const f32, q: *mut f32) -> i32 {
    // SAFETY: the caller's bounds; AVX2 + FMA are enabled on the inlining function.
    unsafe {
        let (a, c) = (_mm256_loadu_ps(p), _mm256_loadu_ps(p.add(8)));
        // [z0 z1 z4 z5 | z2 z3 z6 z7] per part, then put back in order.
        let order = |v: __m256| _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(v), 0xD8));
        let re = order(_mm256_shuffle_ps(a, c, 0x88));
        let im = order(_mm256_shuffle_ps(a, c, 0xDD));
        let (r0, ok0) = four::<SQRT>(_mm256_castps256_ps128(re), _mm256_castps256_ps128(im));
        let (r1, ok1) = four::<SQRT>(_mm256_extractf128_ps(re, 1), _mm256_extractf128_ps(im, 1));
        _mm256_storeu_ps(q, _mm256_set_m128(r1, r0));
        ok0 | (ok1 << 4)
    }
}

/// Four magnitudes and the mask of lanes that equal `hypotf`'s.
#[inline(always)]
unsafe fn four<const SQRT: bool>(re: __m128, im: __m128) -> (__m128, i32) {
    // SAFETY: AVX2 + FMA are enabled on the inlining function.
    unsafe {
        let (x, y) = (_mm256_cvtps_pd(re), _mm256_cvtps_pd(im));
        let d = _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y));
        let (s, guard) = if SQRT {
            (_mm256_sqrt_pd(d), 4)
        } else {
            let hd = _mm256_mul_pd(d, _mm256_set1_pd(0.5));
            let three_halves = _mm256_set1_pd(1.5);
            let mut e = _mm256_cvtps_pd(_mm_rsqrt_ps(_mm256_cvtpd_ps(d)));
            for _ in 0..2 {
                e = _mm256_mul_pd(e, _mm256_fnmadd_pd(_mm256_mul_pd(hd, e), e, three_halves));
            }
            (_mm256_mul_pd(d, e), 2048)
        };
        let zero = _mm256_cmp_pd(d, _mm256_setzero_pd(), _CMP_EQ_OQ);
        let r = _mm256_blendv_pd(s, _mm256_setzero_pd(), zero);
        let lo = _mm256_cmp_pd(
            d,
            _mm256_set1_pd(f64::from_bits(0x39b0_0000_0000_0000)),
            _CMP_GE_OQ,
        );
        let hi = _mm256_cmp_pd(
            d,
            _mm256_set1_pd(f64::from_bits(0x4630_0000_0000_0000)),
            _CMP_LE_OQ,
        );
        let low = _mm256_sub_epi64(
            _mm256_and_si256(_mm256_castpd_si256(r), _mm256_set1_epi64x((1 << 29) - 1)),
            _mm256_set1_epi64x(1 << 28),
        );
        let far = _mm256_or_si256(
            _mm256_cmpgt_epi64(low, _mm256_set1_epi64x(guard)),
            _mm256_cmpgt_epi64(_mm256_set1_epi64x(-guard), low),
        );
        let ok = _mm256_or_pd(
            zero,
            _mm256_and_pd(_mm256_and_pd(lo, hi), _mm256_castsi256_pd(far)),
        );
        (_mm256_cvtpd_ps(r), _mm256_movemask_pd(ok))
    }
}
