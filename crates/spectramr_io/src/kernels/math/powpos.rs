//! `m^g` for a positive finite float32 `m` and a float64 exponent, as `exp(g ln m)` in float64
//! rounded once to float32: branch-free polynomials, so a loop of them vectorises, and the result
//! is a function of `(m, g)` alone on every machine (libm's `powf` varies with the glibc version).
//!
//! `ln m`: `m = 2^e f`, `f` in `[sqrt(1/2), sqrt 2)`, `ln f = 2 atanh(s)`, `s = (f - 1) / (f + 1)`,
//! odd series to `s^19` (truncation below 4e-16). `exp y`: `y = k ln 2 + r` (Cody–Waite split,
//! `|r| <= ln 2 / 2`), Taylor to `r^13 / 13!` (below 1e-17), times `2^k` built in the exponent bits.
//! With `|y| < 700` the float64 result is within a few float64 ulp of `m^g`, so the float32 rounding
//! is the correctly rounded one except within about 1e-15 of a float32 midpoint: against glibc's
//! `powf` (< 1 ulp) results differ by at most 1 ulp, rarely.

use multiversion::multiversion;
use std::f64::consts::LN_2;

const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);

/// `1 / n!` for `n <= 13`.
const INV_FACT: [f64; 14] = {
    let mut t = [1.0; 14];
    let mut f = 1.0;
    let mut n = 1;
    while n < 14 {
        f *= n as f64;
        t[n] = 1.0 / f;
        n += 1;
    }
    t
};

/// `1 / (2 n + 1)` for `n <= 9`.
const INV_ODD: [f64; 10] = {
    let mut t = [1.0; 10];
    let mut n = 0;
    while n < 10 {
        t[n] = 1.0 / (2 * n + 1) as f64;
        n += 1;
    }
    t
};

/// `ln m` in float64 for a positive normal or subnormal float32 `m`.
#[inline(always)]
pub fn ln_f32(m: f32) -> f64 {
    let x = f64::from(m);
    let bits = x.to_bits();
    let e = ((bits >> 52) & 0x7ff) as i64 - 1023;
    let f = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    // Fold f in [sqrt 2, 2) to f / 2, so ln f's series argument stays below 0.172.
    let big = f >= std::f64::consts::SQRT_2;
    let f = if big { f * 0.5 } else { f };
    let e = (e + i64::from(big)) as f64;
    let s = (f - 1.0) / (f + 1.0);
    let z = s * s;
    let mut p = INV_ODD[9];
    for &c in INV_ODD[1..9].iter().rev() {
        p = p * z + c;
    }
    let lnf = 2.0 * s + 2.0 * s * z * p;
    e * LN2_HI + (lnf + e * LN2_LO)
}

/// `exp y` in float64 for `|y| < 700`.
#[inline(always)]
pub fn exp_f64(y: f64) -> f64 {
    let k = (y * (1.0 / LN_2)).round();
    let r = (y - k * LN2_HI) - k * LN2_LO;
    let mut p = INV_FACT[13];
    for &c in INV_FACT[..13].iter().rev() {
        p = p * r + c;
    }
    let e = p;
    e * f64::from_bits(((k as i64 + 1023) as u64) << 52)
}

/// `m^g` rounded to float32, for a positive finite `m` with `|g ln m| < 700`.
#[inline(always)]
pub fn pow_pos(m: f32, g: f64) -> f32 {
    exp_f64(g * ln_f32(m)) as f32
}

/// `x^g` per element as torch's float32 `pow(x, g)` for an exponent without a fast path:
/// [`pow_pos`] where `x` is positive and finite and `|g ln x| < 700`, `powf` elsewhere (zero,
/// infinities, NaN, negatives). Every lane runs the branch-free polynomial so the loop vectorises;
/// the rare lanes outside its domain are redone afterwards.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn pow_row(src: &[f32], g: f32, dst: &mut [f32]) {
    let gd = f64::from(g);
    let mut hard = false;
    for (o, &x) in dst.iter_mut().zip(src) {
        let ok = x > 0.0 && x < f32::INFINITY;
        let y = gd * ln_f32(if ok { x } else { 1.0 });
        let fits = ok & (y.abs() < 700.0);
        hard |= !fits;
        *o = exp_f64(if fits { y } else { 0.0 }) as f32;
    }
    if hard {
        for (o, &x) in dst.iter_mut().zip(src) {
            if !(x > 0.0 && x < f32::INFINITY && (gd * ln_f32(x)).abs() < 700.0) {
                *o = x.powf(g);
            }
        }
    }
}
