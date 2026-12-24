//! `log1p::log1pf` on AVX2 + FMA, four elements per step.
//!
//! `1 + x = 2^k m` with `m` in `[sqrt(1/2), sqrt 2)`, `f = m - 1` (`x` itself when `k = 0`) and
//! `y = k ln 2 + 2 atanh(f / (2 + f))`, the series cut after `z^7`, `z <= 0.0295`: its tail is below
//! `2^-44` relative, and the float64 roundings are far below that. `log1pf` is correctly rounded, so a lane whose
//! `y` lies more than [`GUARD`] float64 ulp (`2^-40` relative) from a float32 midpoint rounds to its
//! bits. Every other lane (negative, non-finite, outside `[2^-100, 2^100]`, near a midpoint) goes
//! alone through the scalar `log1pf`, out of line; a zero is returned as it is.

#![cfg(target_arch = "x86_64")]

use super::log1p::log1pf;
use std::arch::x86_64::*;

const GUARD: i64 = 1 << 12;

/// `dst[i] = log1pf(src[i])` over `min(len)` elements.
///
/// # Safety
/// The CPU supports AVX2 and FMA.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn log1p(src: &[f32], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let mut i = 0;
    while i + 4 <= n {
        // SAFETY: elements i..i + 4 are in bounds of both slices; the caller's contract.
        let ok = unsafe { four(src.as_ptr().add(i), dst.as_mut_ptr().add(i)) };
        if ok != 0xF {
            hard(&src[i..i + 4], &mut dst[i..i + 4], ok);
        }
        i += 4;
    }
    for k in i..n {
        dst[k] = log1pf(src[k]);
    }
}

/// The lanes of one step whose bit in `ok` is clear, through the scalar `log1pf`, out of line.
#[cold]
#[inline(never)]
fn hard(src: &[f32], dst: &mut [f32], ok: i32) {
    for (k, (&x, d)) in src.iter().zip(dst.iter_mut()).enumerate() {
        if ok & (1 << k) == 0 {
            *d = log1pf(x);
        }
    }
}

/// Four values from `p` to `q`, and the mask of lanes equal to `log1pf`.
#[inline(always)]
unsafe fn four(p: *const f32, q: *mut f32) -> i32 {
    // SAFETY: the caller's bounds; AVX2 + FMA are enabled on the inlining function.
    unsafe {
        let set = |v: f64| _mm256_set1_pd(v);
        let bits = |v: i64| _mm256_set1_epi64x(v);
        let x = _mm256_cvtps_pd(_mm_loadu_ps(p));
        let u = _mm256_castpd_si256(_mm256_add_pd(x, set(1.0)));
        // Shifted so that the exponent field of `u + shift` steps at `sqrt(1/2)`, not at 1.
        const ROOT: i64 = 0x3FE6_A09E_667F_3BCD;
        const ONE: i64 = 0x3FF0_0000_0000_0000;
        let up = _mm256_add_epi64(u, bits(ONE - ROOT));
        let e = _mm256_srli_epi64(up, 52);
        let m = _mm256_add_epi64(_mm256_and_si256(up, bits((1 << 52) - 1)), bits(ROOT));
        // The integer `e` as float64 through the 2^52 bias, less the exponent bias.
        let k = _mm256_sub_pd(
            _mm256_castsi256_pd(_mm256_or_si256(e, bits(0x4330_0000_0000_0000))),
            set(4_503_599_627_370_496.0 + 1023.0),
        );
        let near = _mm256_cmp_pd(k, _mm256_setzero_pd(), _CMP_EQ_OQ);
        let f = _mm256_blendv_pd(_mm256_sub_pd(_mm256_castsi256_pd(m), set(1.0)), x, near);
        let s = _mm256_div_pd(f, _mm256_add_pd(f, set(2.0)));
        let z = _mm256_mul_pd(s, s);
        let mut a = set(1.0 / 15.0);
        for d in [13.0, 11.0, 9.0, 7.0, 5.0, 3.0] {
            a = _mm256_fmadd_pd(a, z, set(1.0 / d));
        }
        // 2 s + 2 s z a, so the leading term is exact.
        let s2 = _mm256_add_pd(s, s);
        let atanh = _mm256_fmadd_pd(_mm256_mul_pd(s2, z), a, s2);
        let y = _mm256_fmadd_pd(k, set(std::f64::consts::LN_2), atanh);
        let zero = _mm256_cmp_pd(x, _mm256_setzero_pd(), _CMP_EQ_OQ);
        let r = _mm256_blendv_pd(y, x, zero);
        let lo = _mm256_cmp_pd(x, set(f64::from_bits(0x39B0_0000_0000_0000)), _CMP_GE_OQ);
        let hi = _mm256_cmp_pd(x, set(f64::from_bits(0x4630_0000_0000_0000)), _CMP_LE_OQ);
        let low = _mm256_sub_epi64(
            _mm256_and_si256(_mm256_castpd_si256(r), bits((1 << 29) - 1)),
            bits(1 << 28),
        );
        let far = _mm256_or_si256(
            _mm256_cmpgt_epi64(low, bits(GUARD)),
            _mm256_cmpgt_epi64(bits(-GUARD), low),
        );
        let ok = _mm256_or_pd(
            zero,
            _mm256_and_pd(_mm256_and_pd(lo, hi), _mm256_castsi256_pd(far)),
        );
        _mm_storeu_ps(q, _mm256_cvtpd_ps(r));
        _mm256_movemask_pd(ok)
    }
}
