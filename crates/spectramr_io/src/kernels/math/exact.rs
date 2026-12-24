//! `log1p` and `hypot` computed in this crate, never taken from the host libm: glibc versions
//! round them differently, which made served values depend on the machine (DR, cause 2).
//!
//! - `hypotf`, `hypot`: correctly rounded, ties to even. The result is a floating-point candidate
//!   whose error bound proves its rounding: `hypotf` from float64 arithmetic, `hypot` from fixed-order
//!   double-double steps. Only a value too close to a midpoint for that bound takes the exact
//!   check, which compares the candidate with `sqrt(a^2 + b^2)` in 256-bit integers.
//! - `log1pf`, `log1p`: in `super::log1p`, re-exported here.
//!
//! Every crate call site reaches these through `Real` or `cabs`; `tests/architecture/
//! test_native_libm_owner.py` refuses a direct `hypot`, `ln_1p` or complex `norm` elsewhere.

use num_complex::Complex;

use super::Real;
use super::exact_check::{Fmt, exact};
pub use super::log1p::{log1p, log1pf};

/// `|z|`, the one complex magnitude (num-complex's `norm` calls the host `hypot`).
#[inline(always)]
pub fn cabs<T: Real>(z: Complex<T>) -> T {
    T::hypot(z.re, z.im)
}

/// `cabs(z) > t`, decided from `|z|^2` unless it lies within 2^-50 of `t^2` (both well inside the
/// normal range), which is past the error of either square: the same answer without a `hypot`.
#[inline]
pub fn cabs_gt(z: Complex<f64>, t: f64) -> bool {
    let (q, t2) = (z.norm_sqr(), t * t);
    if (pow2(-1000)..=pow2(1000)).contains(&t2) {
        if q > t2 * (1.0 + pow2(-50)) {
            return true;
        }
        if q < t2 * (1.0 - pow2(-50)) {
            return false;
        }
    }
    cabs(z) > t
}

#[inline]
pub fn hypotf(a: f32, b: f32) -> f32 {
    if a.is_infinite() || b.is_infinite() {
        return f32::INFINITY;
    }
    if a.is_nan() || b.is_nan() {
        return f32::NAN;
    }
    let (x, y) = (f64::from(a), f64::from(b));
    // within one float64 ulp of the exact value: the squares are exact, the sum and sqrt round once
    let r = (x * x + y * y).sqrt();
    if r == 0.0 {
        return 0.0;
    }
    // the 29 bits float32 drops, against the midpoint pattern; normal float32 results only
    let low = (r.to_bits() & ((1 << 29) - 1)) as i64;
    if (f64::from(f32::MIN_POSITIVE)..=f64::from(f32::MAX)).contains(&r)
        && (low - (1 << 28)).abs() > 4
    {
        return r as f32;
    }
    exact(a.abs(), b.abs(), r as f32)
}

#[inline]
pub fn hypot(a: f64, b: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU has fma, just detected (std caches the probe)
        return unsafe { hypot_fma(a, b) };
    }
    hypot_with::<false>(a, b)
}

/// `hypot` with hardware fma products. Every intermediate equals the Dekker path's, since both
/// products are exact, so the two return the same bits (`tests_exact` forces both).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "fma")]
pub(super) fn hypot_fma(a: f64, b: f64) -> f64 {
    hypot_with::<true>(a, b)
}

/// `hypot` with Dekker products only, the path of a CPU without fma.
#[cfg(test)]
pub(super) fn hypot_dekker(a: f64, b: f64) -> f64 {
    hypot_with::<false>(a, b)
}

#[inline(always)]
fn hypot_with<const FMA: bool>(a: f64, b: f64) -> f64 {
    if a.is_infinite() || b.is_infinite() {
        return f64::INFINITY;
    }
    if a.is_nan() || b.is_nan() {
        return f64::NAN;
    }
    let (x, y) = (a.abs().max(b.abs()), a.abs().min(b.abs()));
    if y == 0.0 {
        return x;
    }
    let (ex, ey) = (x.parts().1, y.parts().1);
    // y < x * 2^(1 - g): the exact value is within a quarter ulp of x, never a tie
    if ex - ey >= 28 {
        return x;
    }
    // x scaled into [1, 2): the squares and their errors stay normal
    let k = ex + 52;
    let (xs, ys) = (scale(x, -k), scale(y, -k));
    let (c, sure) = dd_candidate::<FMA>(xs, ys);
    // final when the rounding is proven and rescaling is exact (a normal, finite result)
    if sure && x >= f64::MIN_POSITIVE && k <= 1020 {
        return scale(c, k);
    }
    exact(x, y, scale(c, k))
}

/// `sqrt(x^2 + y^2)` for `1 <= x < 2`, `y <= x`, in fixed-order double-double steps: one Newton
/// step from `sqrt` of the leading part, `c + e` within 2^-98 of the exact value. The rounding is
/// proven unless `c + e` lies within 2^-95 of a midpoint (`false`: take the exact check).
#[inline(always)]
fn dd_candidate<const FMA: bool>(x: f64, y: f64) -> (f64, bool) {
    const M: f64 = pow2(-95);
    let (ph, pl) = two_sq::<FMA>(x);
    let (qh, ql) = two_sq::<FMA>(y);
    let sh = ph + qh;
    let z = sh - ph;
    let sl = ((ph - (sh - z)) + (qh - z)) + (pl + ql);
    let r = sh.sqrt();
    let (rh, rl) = two_sq::<FMA>(r);
    let d = (((sh - rh) - rl) + sl) / (2.0 * r);
    let c = r + d;
    let e = (r - c) + d;
    // half the ulps above and below `c`, for `1 <= c < 4`
    let hu = pow2(-53 + i32::from(c >= 2.0));
    let hd = if c == 1.0 || c == 2.0 { 0.5 * hu } else { hu };
    (c, hu - e > M && hd + e > M)
}

/// `a * a` as `hi + lo` exactly: one fma, or Dekker's product with a Veltkamp split.
#[inline(always)]
fn two_sq<const FMA: bool>(a: f64) -> (f64, f64) {
    if FMA {
        let p = a * a;
        return (p, a.mul_add(a, -p));
    }
    let t = a * 134_217_729.0;
    let hi = t - (t - a);
    let lo = a - hi;
    let p = a * a;
    (p, ((hi * hi - p) + 2.0 * hi * lo) + lo * lo)
}

/// `v * 2^e` for any `e` an f64 exponent can need, in two exact steps.
#[inline(always)]
fn scale(v: f64, e: i32) -> f64 {
    v * pow2(e / 2) * pow2(e - e / 2)
}

/// `2^e` for a normal exponent, `-1022 <= e <= 1023`, from its bits.
#[inline(always)]
const fn pow2(e: i32) -> f64 {
    f64::from_bits(((e + 1023) as u64) << 52)
}
