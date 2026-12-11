//! The column pass's tile gather and scatter for complex64, in 4 x 4 blocks of AVX registers.
//!
//! A complex64 is moved as one 64-bit lane (`unpack`/`permute2f128` move bits and never touch a
//! value, so NaN payloads survive), and the scatter's scale is the same `re c`, `im c` products as
//! the scalar loop. The edges (rows or columns past the last whole block, and a block whose rolled
//! columns wrap) take the scalar loop, so the output equals `pass::tiles`' bit for bit.

use num_complex::Complex;

type C32 = Complex<f32>;

/// Whether the AVX blocks may run (std caches the probe).
pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `t[k n + (r + pre) % n] = from[r inner + c0 + k]` for `r < n`, `k < w`.
pub(super) fn gather(
    from: &[C32],
    t: &mut [C32],
    (n, inner, c0, w, pre): (usize, usize, usize, usize, usize),
) {
    let at = |r: usize| (r + pre) % n;
    let scalar = |t: &mut [C32], r: usize, ks: std::ops::Range<usize>| {
        for k in ks {
            t[k * n + at(r)] = from[r * inner + c0 + k];
        }
    };
    let (nb, wb) = (n / 4 * 4, w / 4 * 4);
    for r in (0..nb).step_by(4) {
        let d = at(r);
        if d + 4 > n {
            (r..r + 4).for_each(|r| scalar(t, r, 0..w));
            continue;
        }
        for k in (0..wb).step_by(4) {
            let src = [0, 1, 2, 3].map(|i| (r + i) * inner + c0 + k);
            let dst = [0, 1, 2, 3].map(|j| (k + j) * n + d);
            // SAFETY: AVX checked by the caller; every index is in bounds (asserted inside).
            unsafe { block(from, src, t, dst, None) };
        }
        (r..r + 4).for_each(|r| scalar(t, r, wb..w));
    }
    (nb..n).for_each(|r| scalar(t, r, 0..w));
}

/// `to[((r + post) % n) inner + c0 + k] = t[k n + r] (* c)` for `r < n`, `k < w`.
pub(super) fn scatter(
    t: &[C32],
    to: &mut [C32],
    (n, inner, c0, w, post): (usize, usize, usize, usize, usize),
    scale: Option<f32>,
) {
    let row = |r: usize| ((r + post) % n) * inner + c0;
    let scalar = |to: &mut [C32], r: usize, ks: std::ops::Range<usize>| {
        let at = row(r);
        for k in ks {
            let v = t[k * n + r];
            to[at + k] = match scale {
                Some(c) => v * c,
                None => v,
            };
        }
    };
    let (nb, wb) = (n / 4 * 4, w / 4 * 4);
    for r in (0..nb).step_by(4) {
        for k in (0..wb).step_by(4) {
            let src = [0, 1, 2, 3].map(|j| (k + j) * n + r);
            let dst = [0, 1, 2, 3].map(|i| row(r + i) + k);
            // SAFETY: as in `gather`.
            unsafe { block(t, src, to, dst, scale) };
        }
        (r..r + 4).for_each(|r| scalar(to, r, wb..w));
    }
    (nb..n).for_each(|r| scalar(to, r, 0..w));
}

/// `dst[j][i] = src[i][j] (* c)` for the 4 x 4 block whose rows start at `src[i]` and `dst[j]`.
///
/// # Safety
/// The CPU supports AVX.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn block(a: &[C32], src: [usize; 4], b: &mut [C32], dst: [usize; 4], c: Option<f32>) {
    use std::arch::x86_64::*;
    assert!(src.iter().all(|&s| s + 4 <= a.len()) && dst.iter().all(|&d| d + 4 <= b.len()));
    let p = a.as_ptr().cast::<f64>();
    let q = b.as_mut_ptr().cast::<f64>();
    // SAFETY: in bounds (asserted); unaligned loads and stores; C32 is two f32s, one 64-bit lane.
    unsafe {
        let [r0, r1, r2, r3] = src.map(|s| _mm256_loadu_pd(p.add(s)));
        let (t0, t1) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1));
        let (t2, t3) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
        let o = [
            _mm256_permute2f128_pd(t0, t2, 0x20),
            _mm256_permute2f128_pd(t1, t3, 0x20),
            _mm256_permute2f128_pd(t0, t2, 0x31),
            _mm256_permute2f128_pd(t1, t3, 0x31),
        ];
        for (o, d) in o.into_iter().zip(dst) {
            let v = match c {
                Some(c) => _mm256_castps_pd(_mm256_mul_ps(_mm256_castpd_ps(o), _mm256_set1_ps(c))),
                None => o,
            };
            _mm256_storeu_pd(q.add(d), v);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn block(_: &[C32], _: [usize; 4], _: &mut [C32], _: [usize; 4], _: Option<f32>) {
    unreachable!("available() is false off x86_64")
}
