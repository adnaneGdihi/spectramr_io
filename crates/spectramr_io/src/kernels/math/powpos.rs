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
use multiversion::target::target_cfg_f;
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

// The fast path: the same m^g from a 7-bit table logarithm (`m * PF_INV[i]` exact, ln(1 + r)
// to r^6 for |r| <= 2^-8) and a 6-bit table exponential (2^(j / 64) times e^r to r^5 for
// |r| <= ln 2 / 128): no division, half the terms. Its result A and pow_pos's float64 E are each
// within 2^-48 (1 + |g| + 2|y|) of e^y relative (truncation below 2^-54; the roundings of y are
// |g| 2^-52 and |y| 2^-51, of the tables and the sums below 2^-50; a factor 4 of slack on the
// sum), so where A's 29 dropped bits sit farther than that from a float32 midpoint, A and E
// round to the same float32 (Ziv's test). Lanes that fail it, or whose result is not a normal
// float32, take pow_pos.

/// Ziv's margin in units of 2^-29 float32 ulp: `ZIV_UNIT (1 + |g| + 2|y|) + 1` (the relative
/// bound above times 2^53).
pub const ZIV_UNIT: f64 = 128.0;
const PF_LN2_64_HI: f64 = f64::from_bits(0x3f86_2e42_fee0_0000);
const PF_LN2_64_LO: f64 = f64::from_bits(0x3d8a_39ef_3579_3c76);
const PF_64_LN2: f64 = f64::from_bits(0x4057_1547_652b_82fe);

/// The fast path's `(A rounded to float32, accepted)` for a positive finite `m`; a lane it does
/// not accept takes [`pow_pos`] (the value is then meaningless).
#[inline(always)]
pub fn pow_fast(m: f32, g: f64) -> (f32, bool) {
    use super::powpos_tab::{PF_EXP2, PF_INV, PF_LNC};
    let bits = f64::from(m).to_bits();
    let e = (((bits >> 52) & 0x7ff) as i64 - 1023) as f64;
    let mant = bits & 0x000f_ffff_ffff_ffff;
    let i = (mant >> 45) as usize & 127;
    let r = f64::from_bits(mant | 0x3ff0_0000_0000_0000) * f64::from_bits(PF_INV[i]) - 1.0;
    let p = r * (1.0 + r * (-0.5 + r * (1.0 / 3.0 + r * (-0.25 + r * (0.2 + r * (-1.0 / 6.0))))));
    let ln = e * LN2_HI + (f64::from_bits(PF_LNC[i]) + (p + e * LN2_LO));
    let y = g * ln;
    let k = (y * PF_64_LN2).round().clamp(-65536.0, 65536.0);
    let r = (y - k * PF_LN2_64_HI) - k * PF_LN2_64_LO;
    let q = r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0)))));
    let ki = k as i64;
    let t = f64::from_bits(PF_EXP2[(ki & 63) as usize]);
    let a = (t + t * q) * f64::from_bits(((((ki >> 6) + 1023) as u64) & 0x7ff) << 52);
    let low = (a.to_bits() & ((1 << 29) - 1)) as f64;
    let margin = ZIV_UNIT * (1.0 + g.abs() + 2.0 * y.abs()) + 1.0;
    let normal = (1.1754943508222875e-38..1.7014118346046923e38).contains(&a);
    (a as f32, normal & ((low - 268_435_456.0).abs() > margin))
}

/// [`pow_fast`] on fused multiply-adds (powpos.cu's device path): the same tables, polynomials and
/// Ziv margin, a 1.5 2^52 shifter for `k`, the scale added to the exponent bits, and subnormal `m`
/// or `|y| >= 87` declined. Each step's error is at most [`pow_fast`]'s, so an accepted lane is
/// the same float32 rounding of [`pow_pos`]. Only for an fma target: elsewhere `mul_add` is libm.
#[inline(always)]
pub fn pow_fast_fma(m: f32, g: f64) -> (f32, bool) {
    use super::powpos_tab::{PF_EXP2, PF_INV, PF_LNC};
    const SHIFTER: f64 = 6_755_399_441_055_744.0;
    let b = m.to_bits();
    let i = (b >> 16) as usize & 127;
    let e = f64::from((b >> 23) as i32 - 127);
    let f = f64::from(f32::from_bits((b & 0x7f_ffff) | 0x3f80_0000));
    let r = f.mul_add(f64::from_bits(PF_INV[i]), -1.0);
    let mut p = r.mul_add(-1.0 / 6.0, 0.2);
    for c in [-0.25, 1.0 / 3.0, -0.5, 1.0] {
        p = r.mul_add(p, c);
    }
    let ln = e.mul_add(LN2_HI, f64::from_bits(PF_LNC[i]) + e.mul_add(LN2_LO, r * p));
    let y = g * ln;
    let ok = b >= 0x0080_0000 && y.abs() < 87.0;
    let y = if ok { y } else { 0.0 };
    let kd = y.mul_add(PF_64_LN2, SHIFTER);
    let ki = kd.to_bits() as u32 as i32;
    let kd = kd - SHIFTER;
    let rr = (-kd).mul_add(PF_LN2_64_LO, (-kd).mul_add(PF_LN2_64_HI, y));
    let mut q = rr.mul_add(1.0 / 120.0, 1.0 / 24.0);
    for c in [1.0 / 6.0, 0.5, 1.0] {
        q = rr.mul_add(q, c);
    }
    let t = f64::from_bits(PF_EXP2[(ki & 63) as usize]);
    let a = t.mul_add(rr * q, t);
    let a = f64::from_bits(
        a.to_bits()
            .wrapping_add(((i64::from(ki >> 6)) << 52) as u64),
    );
    let low = (a.to_bits() & ((1 << 29) - 1)) as f64;
    let margin = ZIV_UNIT.mul_add(2.0f64.mul_add(y.abs(), 1.0 + g.abs()), 1.0);
    (a as f32, ok & ((low - 268_435_456.0).abs() > margin))
}

#[inline(always)]
fn fast<const FMA: bool>(m: f32, g: f64) -> (f32, bool) {
    if FMA {
        pow_fast_fma(m, g)
    } else {
        pow_fast(m, g)
    }
}

/// `x^g` per element as torch's float32 `pow(x, g)` for an exponent without a fast path:
/// [`pow_pos`] where `x` is positive and finite and `|g ln x| < 700`, `powf` elsewhere (zero,
/// infinities, NaN, negatives). Every lane runs the branch-free polynomial so the loop vectorises;
/// the rare lanes outside its domain are redone afterwards.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
pub fn pow_row(src: &[f32], g: f32, dst: &mut [f32]) {
    if target_cfg_f!(target_feature = "fma") {
        pow_row_with::<true>(src, g, dst)
    } else {
        pow_row_with::<false>(src, g, dst)
    }
}

/// [`pow_row`] through [`pow_fast_fma`] (`FMA`) or [`pow_fast`].
#[inline(always)]
pub fn pow_row_with<const FMA: bool>(src: &[f32], g: f32, dst: &mut [f32]) {
    let gd = f64::from(g);
    let mut hard = false;
    for (o, &x) in dst.iter_mut().zip(src) {
        let ok = x > 0.0 && x < f32::INFINITY;
        let (v, fast) = fast::<FMA>(if ok { x } else { 1.0 }, gd);
        hard |= !(ok & fast);
        *o = v;
    }
    if hard {
        for (o, &x) in dst.iter_mut().zip(src) {
            if !(x > 0.0 && x < f32::INFINITY && fast::<FMA>(x, gd).1) {
                *o = pow_slow(x, g);
            }
        }
    }
}

/// One lane of the exact definition: [`pow_pos`] on its domain, `powf` off it.
#[inline]
pub fn pow_slow(x: f32, g: f32) -> f32 {
    let gd = f64::from(g);
    if x > 0.0 && x < f32::INFINITY && (gd * ln_f32(x)).abs() < 700.0 {
        pow_pos(x, gd)
    } else {
        x.powf(g)
    }
}
