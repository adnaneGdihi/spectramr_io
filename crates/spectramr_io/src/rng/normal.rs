//! The float32 standard normal: Box–Muller in float32 on 24-bit uniforms, four normals per
//! Philox block, blocks generated a batch at a time in lane-major order so both the Philox rounds
//! and the transform compile to SIMD (`multiversion`).
//!
//! Draw `i` reads block `i / 4` of its own domain; pair `p = (i % 4) / 2` takes words `2p`,
//! `2p + 1`: `u1 = ((w >> 8) + 1) 2^-24` in `(0, 1]`, `u2 = (w' >> 8) 2^-24`, `r = sqrt(-2 ln u1)`,
//! draw `4k + 2p` = `r cos(2 pi u2)`, `4k + 2p + 1` = `r sin(2 pi u2)`. `ln`, `sin` and `cos` are
//! Cephes' float32 polynomials evaluated here (about 2 ulp), not libm, and no operation is fused,
//! so a draw is bitwise the same on every x86-64 instruction set and platform. `|z| <= 5.77`.

use super::super::kernels::philox::philox4x32_10;
use multiversion::multiversion;

/// Blocks per batch: 1 KiB of normals.
pub const BATCH: usize = 64;

/// Philox4x32-10 of the counters `[first + j, domain, 0]` for `j < BATCH`, lane-major.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
pub(super) fn philox_batch(key: [u32; 2], domain: u32, first: u64, w: &mut [[u32; BATCH]; 4]) {
    for j in 0..BATCH {
        let b = first.wrapping_add(j as u64);
        let c = philox4x32_10([b as u32, (b >> 32) as u32, domain, 0], key);
        (w[0][j], w[1][j], w[2][j], w[3][j]) = (c[0], c[1], c[2], c[3]);
    }
}

/// Cephes `logf` on positive normal floats (the device's `cephes_ln`, bitwise).
#[inline(always)]
pub(crate) fn ln(x: f32) -> f32 {
    let bits = x.to_bits();
    let m = f32::from_bits((bits & 0x007f_ffff) | 0x3f00_0000);
    let small = m < std::f32::consts::FRAC_1_SQRT_2;
    let e = ((bits >> 23) as i32 - 126 - i32::from(small)) as f32;
    let x = if small { m + m - 1.0 } else { m - 1.0 };
    let z = x * x;
    let mut y = 7.037_683_6e-2 * x - 1.151_461e-1;
    for c in [
        1.167_699_9e-1,
        -1.242_014_1e-1,
        1.424_932_3e-1,
        -1.666_805_8e-1,
        2.000_071_4e-1,
        -2.499_999_4e-1,
        3.333_333e-1,
    ] {
        y = y * x + c;
    }
    y = y * x * z;
    y += -2.121_944_4e-4 * e;
    y += -0.5 * z;
    (x + y) + 0.693_359_4 * e
}

/// `(sin, cos)` of `2 pi u` for `u` in `[0, 1)`: quadrant from `u` exactly, Cephes polynomials on
/// `[-pi/4, pi/4]`.
#[inline(always)]
fn sincos_turns(u: f32) -> (f32, f32) {
    let q = (u * 4.0 + 0.5) as i32;
    let x = (u - q as f32 * 0.25) * std::f32::consts::TAU;
    let z = x * x;
    let s = x + x * z * ((-1.951_529_6e-4 * z + 8.332_161e-3) * z - 1.666_665_5e-1);
    let c = 1.0 - 0.5 * z + z * z * ((2.443_315_7e-5 * z - 1.388_731_6e-3) * z + 4.166_664_6e-2);
    let (s, c) = if q & 1 == 1 { (c, -s) } else { (s, c) };
    if q & 2 == 2 { (-s, -c) } else { (s, c) }
}

/// The `4 * BATCH` normals of one Philox batch, in draw order.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2"))]
fn transform(w: &[[u32; BATCH]; 4], out: &mut [f32; 4 * BATCH]) {
    const SCALE: f32 = 1.0 / (1u32 << 24) as f32;
    for p in 0..2 {
        let mut z = [[0f32; BATCH]; 2];
        for j in 0..BATCH {
            let u1 = (((w[2 * p][j] >> 8) + 1) as i32) as f32 * SCALE;
            let u2 = ((w[2 * p + 1][j] >> 8) as i32) as f32 * SCALE;
            let r = (-2.0 * ln(u1)).sqrt();
            let (s, c) = sincos_turns(u2);
            (z[0][j], z[1][j]) = (r * c, r * s);
        }
        for j in 0..BATCH {
            out[4 * j + 2 * p] = z[0][j];
            out[4 * j + 2 * p + 1] = z[1][j];
        }
    }
}

/// Draws `start .. start + out.len()` of the float32 normal in `domain` under `key`.
pub fn fill(key: [u32; 2], domain: u32, start: u64, out: &mut [f32]) {
    let mut w = [[0u32; BATCH]; 4];
    let mut z = [0f32; 4 * BATCH];
    let per = 4 * BATCH as u64;
    let mut done = 0usize;
    while done < out.len() {
        let i = start + done as u64;
        let (batch, skip) = (i / per, (i % per) as usize);
        philox_batch(key, domain, batch * BATCH as u64, &mut w);
        transform(&w, &mut z);
        let n = (4 * BATCH - skip).min(out.len() - done);
        out[done..done + n].copy_from_slice(&z[skip..skip + n]);
        done += n;
    }
}
