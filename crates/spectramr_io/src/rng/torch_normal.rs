//! `torch.randn(n, dtype=complex64 | complex128, generator=torch.Generator().manual_seed(seed))` on
//! the CPU, bitwise, without reading torch: the MT19937 engine of `torch_perm` and ATen's
//! `normal_fill` over the `2n` reals of `view_as_real`, with `std = 1 / sqrt(2)` (torch halves the
//! variance of each part). For owners that seed a local torch generator
//! (`estimate_csm_power_iter`'s start vector).
//!
//! What `normal_fill` does: every real gets a uniform `u` first (float32: `(w & (2^24 - 1)) 2^-24`
//! from one 32-bit word; float64: the low 53 bits of `w1 << 32 | w2`, two words). Then each block
//! of 16 is Box-Muller'd in place, `u1 = 1 - d[j]`, `u2 = d[j + 8]`, `r = sqrt(-2 ln u1)`,
//! `d[j] = r cos(2 pi u2) std`, `d[j + 8] = r sin(2 pi u2) std`, `j < 8`. A length that is not a
//! multiple of 16 draws 16 fresh uniforms over the last 16 reals and transforms them again.
//!
//! float32 takes `normal_fill_AVX2`, the path of every AVX2 or AVX-512 CPU: `log256_ps` and
//! `sincos256_ps` of `avx_mathfun.h` (Cephes polynomials), transcribed below with the multiply-adds
//! GCC contracted into FMAs in the shipped wheel (found by matching torch 2.14 bitwise; the
//! log's `y z + e q1` and the cosine's `y z - z / 2` are among them), and `2 pi` rounded to
//! float32. A CPU without AVX2 runs torch's scalar float32 `normal_fill` instead, which this does
//! not reproduce. float64 is the scalar path with libm `log`, `cos`, `sin` (glibc's on Linux, as
//! torch's) and `2 pi` in float64.
//!
//! Fewer than 16 reals take torch's serial `normal_distribution`, which this refuses. Torch keeps
//! the low 32 bits of the seed, and so does this. Peak memory: the output.

use super::super::core::error::{Error, Result};
use super::torch_perm::Mt19937;
use multiversion::multiversion;

/// The reals of the smallest draw served (torch's `normal_fill` threshold).
pub const MIN_REALS: usize = 16;

/// Element types with a torch-bitwise complex `randn`.
pub trait TorchRandn: Copy + Default {
    /// `view_as_real(torch.randn(n, dtype=complex))` flattened: `2 n` reals, real part first.
    fn randn_complex(seed: u64, n: usize) -> Result<Vec<Self>>;
}

fn reals(n: usize) -> Result<usize> {
    let m = n
        .checked_mul(2)
        .ok_or_else(|| Error::Overflow(format!("{n} complex draws overflow")))?;
    if m < MIN_REALS {
        return Err(Error::Value(format!(
            "torch draws fewer than {MIN_REALS} reals serially, which is not reproduced; got {m}"
        )));
    }
    Ok(m)
}

/// `normal_fill`'s two passes over `d` with `uniform` and the 16-real transform `block`.
#[inline(always)]
fn normal_fill<T: Copy>(d: &mut [T], mut uniform: impl FnMut() -> T, block: impl Fn(&mut [T])) {
    let n = d.len();
    d.iter_mut().for_each(|v| *v = uniform());
    let mut i = 0;
    while i + 16 <= n {
        block(&mut d[i..i + 16]);
        i += 16;
    }
    if !n.is_multiple_of(16) {
        let tail = &mut d[n - 16..];
        tail.iter_mut().for_each(|v| *v = uniform());
        block(tail);
    }
}

// The `_ps256_cephes_*` constants of `avx_mathfun.h`, as the C double literals round to float32.
const fn f(bits: u32) -> f32 {
    f32::from_bits(bits)
}
const SQRTHF: f32 = f(0x3f35_04f3);
const LOG_P: [f32; 9] = [
    f(0x3d90_21bb),
    f(0xbdeb_d1b8),
    f(0x3def_251a),
    f(0xbdfe_5d4f),
    f(0x3e11_e9bf),
    f(0xbe2a_ae50),
    f(0x3e4c_ceac),
    f(0xbe7f_fffc),
    f(0x3eaa_aaaa),
];
const LOG_Q1: f32 = f(0xb95e_8083);
const LOG_Q2: f32 = f(0x3f31_8000);
const FOPI: f32 = f(0x3fa2_f983);
const DP: [f32; 3] = [f(0x3f49_0000), f(0x397d_a000), f(0x3322_2169)];
const SIN_P: [f32; 3] = [f(0xb94c_a1f9), f(0x3c08_839e), f(0xbe2a_aaa3)];
const COS_P: [f32; 3] = [f(0x37cc_f5ce), f(0xbab6_061a), f(0x3d2a_aaa5)];

/// `log256_ps` on one lane, for `x` in `(0, 1]`.
#[inline(always)]
fn log_ps(x: f32) -> f32 {
    let xi = x.max(f32::from_bits(0x0080_0000)).to_bits();
    let mut e = ((xi >> 23) as i32 - 0x7f) as f32 + 1.0;
    let mut x = f32::from_bits((xi & !0x7f80_0000) | 0.5f32.to_bits());
    let mask = x < SQRTHF;
    let tmp = if mask { x } else { 0.0 };
    x -= 1.0;
    e -= if mask { 1.0 } else { 0.0 };
    x += tmp;
    let z = x * x;
    let mut y = LOG_P[0];
    for &p in &LOG_P[1..] {
        y = y.mul_add(x, p);
    }
    y *= x;
    y = y.mul_add(z, e * LOG_Q1);
    y -= z * 0.5;
    x += y;
    e.mul_add(LOG_Q2, x)
}

/// `sincos256_ps` on one lane: `(sin x, cos x)`.
#[inline(always)]
fn sincos_ps(x: f32) -> (f32, f32) {
    let sign = x.to_bits() & 0x8000_0000;
    let mut x = f32::from_bits(x.to_bits() & 0x7fff_ffff);
    let j = ((x * FOPI) as i32 + 1) & !1;
    let y = j as f32;
    let sign_sin = sign ^ (((j & 4) as u32) << 29);
    let sign_cos = ((!(j - 2) & 4) as u32) << 29;
    for d in DP {
        x = y.mul_add(-d, x);
    }
    let z = x * x;
    let mut c = COS_P[0].mul_add(z, COS_P[1]).mul_add(z, COS_P[2]) * z;
    c = c.mul_add(z, -(z * 0.5)) + 1.0;
    let s = (SIN_P[0].mul_add(z, SIN_P[1]).mul_add(z, SIN_P[2]) * z).mul_add(x, x);
    // The selection adds +0 to both lanes (`ysin1 + ysin2`), which turns a -0 into +0.
    let (s, c) = if j & 2 == 0 { (s, c) } else { (c, s) };
    (
        f32::from_bits((s + 0.0).to_bits() ^ sign_sin),
        f32::from_bits((c + 0.0).to_bits() ^ sign_cos),
    )
}

#[multiversion(targets("x86_64+avx2+fma"))]
fn fill_f32(seed: u64, d: &mut [f32]) {
    let mut mt = Mt19937::new(seed as u32);
    let std = (1.0f64 / 2f64.sqrt()) as f32;
    let two_pi = (2.0 * std::f64::consts::PI) as f32;
    let uniform = || (mt.random() & 0x00ff_ffff) as f32 * (1.0 / 16_777_216.0);
    normal_fill(d, uniform, |b| {
        for j in 0..8 {
            let r = (-2.0 * log_ps(1.0 - b[j])).sqrt();
            let (s, c) = sincos_ps(two_pi * b[j + 8]);
            b[j] = (r * c).mul_add(std, 0.0);
            b[j + 8] = (r * s).mul_add(std, 0.0);
        }
    });
}

#[multiversion(targets("x86_64+avx2+fma"))]
fn fill_f64(seed: u64, d: &mut [f64]) {
    let mut mt = Mt19937::new(seed as u32);
    let std = 1.0f64 / 2f64.sqrt();
    let uniform = || {
        let w = (u64::from(mt.random()) << 32) | u64::from(mt.random());
        (w & ((1u64 << 53) - 1)) as f64 * (1.0 / 9_007_199_254_740_992.0)
    };
    normal_fill(d, uniform, |b| {
        for j in 0..8 {
            let r = (-2.0 * (1.0 - b[j]).ln()).sqrt();
            let theta = 2.0 * std::f64::consts::PI * b[j + 8];
            b[j] = (r * theta.cos()).mul_add(std, 0.0);
            b[j + 8] = (r * theta.sin()).mul_add(std, 0.0);
        }
    });
}

impl TorchRandn for f32 {
    fn randn_complex(seed: u64, n: usize) -> Result<Vec<f32>> {
        let mut d = vec![0.0; reals(n)?];
        fill_f32(seed, &mut d);
        Ok(d)
    }
}

impl TorchRandn for f64 {
    fn randn_complex(seed: u64, n: usize) -> Result<Vec<f64>> {
        let mut d = vec![0.0; reals(n)?];
        fill_f64(seed, &mut d);
        Ok(d)
    }
}
