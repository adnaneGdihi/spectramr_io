//! complex64 `|z|`, bitwise equal to [`exact::hypotf`] per element, and its peak. On AVX2 + FMA the
//! work is `cmag_avx2`; this module holds the candidate rule and the portable path.
//!
//! `hypotf` returns its float64 candidate `sqrt(re^2 + im^2)` rounded to float32 whenever that
//! candidate is a normal float32 away from a rounding midpoint; that test is branch-free, so a
//! block of [`B`] lanes computes it on every lane at once. A block holding any other lane
//! (non-finite input, a subnormal result, a candidate within 4 float64 ulp of a float32 midpoint)
//! is recomputed through the scalar `hypotf`, so the output never depends on which path ran.
//! A zero candidate is exact (`hypotf` returns `+0` for it), so zero-filled data stays on the
//! vector path.

use super::exact::hypotf;
use multiversion::multiversion;
use num_complex::Complex;

/// Lanes per block: two AVX-512 float64 vectors, four AVX2 ones.
pub const B: usize = 16;

const LO: f64 = f32::MIN_POSITIVE as f64;
const HI: f64 = f32::MAX as f64;

/// The vector candidate of one element and whether `hypotf` would return exactly it.
#[inline(always)]
fn candidate(z: Complex<f32>) -> (f32, bool) {
    let (x, y) = (f64::from(z.re), f64::from(z.im));
    let r = (x * x + y * y).sqrt();
    let low = (r.to_bits() & ((1 << 29) - 1)) as i64 - (1 << 28);
    let ok = r == 0.0 || ((LO..=HI).contains(&r) && !(-4..=4).contains(&low));
    (r as f32, ok)
}

/// `dst[i] = hypotf(src[i])` over `min(len)` elements: `cmag_avx2` (explicit ymm intrinsics) on
/// AVX2 + FMA, else the portable [`B`]-lane blocks.
pub fn magnitude_f32(src: &[Complex<f32>], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // vsqrtpd is cheaper than rsqrt + Newton on Skylake-SP (1.33 vs 1.85 ns/element) and dearer
        // on Broadwell (2.70 vs 2.26); AVX-512 separates the two families here.
        // SAFETY: AVX2 and FMA were just detected.
        return unsafe {
            if std::arch::is_x86_feature_detected!("avx512f") {
                super::cmag_avx2::magnitude_sqrt(src, dst)
            } else {
                super::cmag_avx2::magnitude(src, dst)
            }
        };
    }
    magnitude_blocks(src, dst)
}

/// The portable path for CPUs without AVX2. The compiler keeps it scalar (the per-block check and
/// the `hypotf` call defeat auto-vectorisation; objdump shows xmm-only code), so it carries no
/// multiversion targets.
pub(super) fn magnitude_blocks(src: &[Complex<f32>], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let (src, dst) = (&src[..n], &mut dst[..n]);
    let (db, dr) = dst.as_chunks_mut::<B>();
    let (sb, sr) = src.as_chunks::<B>();
    for (d, s) in db.iter_mut().zip(sb) {
        let mut bad = false;
        for (o, &z) in d.iter_mut().zip(s) {
            let (r, ok) = candidate(z);
            *o = r;
            bad |= !ok;
        }
        if bad {
            d.iter_mut()
                .zip(s)
                .for_each(|(o, z)| *o = hypotf(z.re, z.im));
        }
    }
    dr.iter_mut()
        .zip(sr)
        .for_each(|(o, z)| *o = hypotf(z.re, z.im));
}

/// The largest `hypotf(z)` of `src`, NaN when any is NaN (as `select::peak_abs` keeps one), `None`
/// when empty. The magnitudes go block by block through a stack scratch, never a full plane.
pub fn peak_magnitude(src: &[Complex<f32>]) -> Option<f32> {
    let mut a = [0f32; 1024];
    let mut peak: Option<f32> = None;
    for s in src.chunks(a.len()) {
        let a = &mut a[..s.len()];
        magnitude_f32(s, a);
        let m = max_nan(a);
        peak = Some(match peak {
            None => m,
            Some(p) if p.is_nan() || m.is_nan() => f32::NAN,
            Some(p) => p.max(m),
        });
    }
    peak
}

/// The maximum of `a` (non-empty), NaN when any element is NaN.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn max_nan(a: &[f32]) -> f32 {
    let mut m = f32::NEG_INFINITY;
    let mut nan = false;
    for &v in a {
        nan |= v.is_nan();
        m = if v > m { v } else { m };
    }
    if nan { f32::NAN } else { m }
}
