//! The float64 standard normal, Box–Muller on two 53-bit uniforms per Philox block: the draws
//! `stream.rs` documents, with `ln`, `sin` and `cos` evaluated here instead of by the platform
//! libm. Blocks are generated a batch at a time in lane-major order (`normal::philox_batch`) and
//! transformed branch-free, so both compile to SIMD.
//!
//! The polynomials are fdlibm's (musl `log.c`, `__sin.c`, `__cos.c`, and the medium-argument
//! path of `__rem_pio2.c` with all three Cody–Waite stages always taken), each under 1 ulp. No
//! operation is fused, so a draw is bitwise the same on every x86-64 instruction set. Against
//! glibc a draw differs by at most a few ulp (`tests_normal64.rs` measures it).

// fdlibm's literals are kept digit for digit so they can be checked against the source.
#![allow(clippy::excessive_precision)]

use super::normal::{BATCH, philox_batch};
use multiversion::multiversion;

const TWO_M53: f64 = 1.0 / (1u64 << 53) as f64;

/// fdlibm `log` on positive normal `x`: the crate's one float64 log, bitwise on the device (`fd_log`).
#[inline(always)]
pub(super) fn ln(x: f64) -> f64 {
    const LN2_HI: f64 = 6.931_471_803_691_238_164_90e-01;
    const LN2_LO: f64 = 1.908_214_929_270_587_700_02e-10;
    const LG: [f64; 7] = [
        6.666_666_666_666_735_130e-01,
        3.999_999_999_940_941_908e-01,
        2.857_142_874_366_239_149e-01,
        2.222_219_843_214_978_396e-01,
        1.818_357_216_161_805_012e-01,
        1.531_383_769_920_937_332e-01,
        1.479_819_860_511_658_591e-01,
    ];
    let bits = x.to_bits();
    let hx = ((bits >> 32) as u32).wrapping_add(0x3ff0_0000 - 0x3fe6_a09e);
    let k = (hx >> 20) as i32 - 0x3ff;
    let hx = (hx & 0x000f_ffff) + 0x3fe6_a09e;
    let m = f64::from_bits((u64::from(hx) << 32) | (bits & 0xffff_ffff));
    let f = m - 1.0;
    let hfsq = 0.5 * f * f;
    let s = f / (2.0 + f);
    let z = s * s;
    let w = z * z;
    let t1 = w * (LG[1] + w * (LG[3] + w * LG[5]));
    let t2 = z * (LG[0] + w * (LG[2] + w * (LG[4] + w * LG[6])));
    let dk = f64::from(k);
    s * (hfsq + (t2 + t1)) + dk * LN2_LO - hfsq + f + dk * LN2_HI
}

/// fdlibm `__sin(x, y, 1)` on `[-pi/4, pi/4]`, `y` the tail of the reduced argument.
#[inline(always)]
fn ksin(x: f64, y: f64) -> f64 {
    const S: [f64; 6] = [
        -1.666_666_666_666_663_243_48e-01,
        8.333_333_333_322_489_461_24e-03,
        -1.984_126_982_985_794_931_34e-04,
        2.755_731_370_707_006_767_89e-06,
        -2.505_076_025_340_686_341_95e-08,
        1.589_690_995_211_550_102_21e-10,
    ];
    let z = x * x;
    let w = z * z;
    let r = S[1] + z * (S[2] + z * S[3]) + z * w * (S[4] + z * S[5]);
    let v = z * x;
    x - ((z * (0.5 * y - v * r) - y) - v * S[0])
}

/// fdlibm `__cos(x, y)` on `[-pi/4, pi/4]`.
#[inline(always)]
fn kcos(x: f64, y: f64) -> f64 {
    const C: [f64; 6] = [
        4.166_666_666_666_660_190_37e-02,
        -1.388_888_888_887_410_957_49e-03,
        2.480_158_728_947_672_941_78e-05,
        -2.755_731_435_139_066_330_35e-07,
        2.087_572_321_298_174_827_90e-09,
        -1.135_964_755_778_819_482_65e-11,
    ];
    let z = x * x;
    let w = z * z;
    let r = z * (C[0] + z * (C[1] + z * C[2])) + w * w * (C[3] + z * (C[4] + z * C[5]));
    let hz = 0.5 * z;
    let w = 1.0 - hz;
    w + (((1.0 - w) - hz) + (z * r - x * y))
}

/// `(sin x, cos x)` for `x` in `[0, 2 pi)`: `x - n pi/2` in three Cody–Waite stages, `n <= 4`.
#[inline(always)]
fn sincos(x: f64) -> (f64, f64) {
    const TOINT: f64 = 1.5 / f64::EPSILON;
    const INVPIO2: f64 = std::f64::consts::FRAC_2_PI;
    const P1: f64 = 1.570_796_326_734_125_614_17e+00;
    const P2: f64 = 6.077_100_506_303_965_976_60e-11;
    const P3: f64 = 2.022_266_248_711_166_455_80e-21;
    const P3T: f64 = 8.478_427_660_368_899_569_97e-32;
    let fnn = x * INVPIO2 + TOINT - TOINT;
    let n = fnn as i32;
    // Each later stage replaces the previous tail term, as `__rem_pio2.c` does.
    let r = x - fnn * P1;
    let (t, w) = (r, fnn * P2);
    let r = t - w;
    let (t, w) = (r, fnn * P3);
    let r = t - w;
    let w = fnn * P3T - ((t - r) - w);
    let y0 = r - w;
    let y1 = (r - y0) - w;
    let (s, c) = (ksin(y0, y1), kcos(y0, y1));
    let (s, c) = if n & 1 == 1 { (c, -s) } else { (s, c) };
    if n & 2 == 2 { (-s, -c) } else { (s, c) }
}

/// The two normals of the block whose `u64` pairs are `a` and `b`.
#[inline(always)]
pub(super) fn box_muller(a: u64, b: u64) -> [f64; 2] {
    let u1 = ((a >> 11) + 1) as f64 * TWO_M53;
    let u2 = (b >> 11) as f64 * TWO_M53;
    let r = (-2.0 * ln(u1)).sqrt();
    let (s, c) = sincos(std::f64::consts::TAU * u2);
    [r * c, r * s]
}

/// The `2 * BATCH` normals of one Philox batch, in draw order.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn transform(w: &[[u32; BATCH]; 4], out: &mut [f64; 2 * BATCH]) {
    let mut z = [[0f64; BATCH]; 2];
    for j in 0..BATCH {
        let a = (u64::from(w[0][j]) << 32) | u64::from(w[1][j]);
        let b = (u64::from(w[2][j]) << 32) | u64::from(w[3][j]);
        [z[0][j], z[1][j]] = box_muller(a, b);
    }
    for j in 0..BATCH {
        out[2 * j] = z[0][j];
        out[2 * j + 1] = z[1][j];
    }
}

/// Draws `start .. start + out.len()` of the float64 normal in `domain` under `key`.
pub fn fill(key: [u32; 2], domain: u32, start: u64, out: &mut [f64]) {
    let mut w = [[0u32; BATCH]; 4];
    let mut z = [0f64; 2 * BATCH];
    let per = 2 * BATCH as u64;
    let mut done = 0usize;
    while done < out.len() {
        let i = start + done as u64;
        let (batch, skip) = (i / per, (i % per) as usize);
        philox_batch(key, domain, batch * BATCH as u64, &mut w);
        transform(&w, &mut z);
        let n = (2 * BATCH - skip).min(out.len() - done);
        out[done..done + n].copy_from_slice(&z[skip..skip + n]);
        done += n;
    }
}

#[cfg(test)]
#[path = "tests_normal64.rs"]
mod tests;
