//! The column pass's tile gather and scatter for complex64, in 4 x 4 blocks of AVX registers.
//!
//! A complex64 is moved as one 64-bit lane (`unpack`/`permute2f128` move bits and never touch a
//! value, so NaN payloads survive), and the scatter's scale is the same `re c`, `im c` products as
//! the scalar loop. The edges (rows or columns past the last whole block, and a block whose rolled
//! columns wrap) take the scalar loop, so the output equals `pass::tiles`' bit for bit.

use num_complex::Complex;

type C32 = Complex<f32>;

/// Whether the tile pass takes the AVX blocks: only on AVX-512 parts (std caches the probe). On
/// Broadwell (AVX2, no AVX-512) they measured slower than the scalar tile copy at t=1
/// (cartesian_undersamp 22.4 -> 27.3 ms on gen9; 23.5 -> 20.7 ms on gen10).
pub(super) fn available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx512f")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// `t[k n + (r + pre) % n] = from[r inner + c0 + k]` for `r < n`, `k < w`.
pub(super) fn gather(from: &[C32], t: &mut [C32], g: (usize, usize, usize, usize, usize)) {
    let (n, inner, c0, w, _) = g;
    assert!(t.len() >= w * n && (n == 0 || from.len() >= (n - 1) * inner + c0 + w));
    // SAFETY: AVX checked by `available` at the call site; bounds asserted above.
    unsafe { gather_avx(from, t, g) }
}

/// `to[((r + post) % n) inner + c0 + k] = t[k n + r] (* c)` for `r < n`, `k < w`.
pub(super) fn scatter(
    t: &[C32],
    to: &mut [C32],
    g: (usize, usize, usize, usize, usize),
    c: Option<f32>,
) {
    let (n, inner, c0, w, _) = g;
    assert!(t.len() >= w * n && (n == 0 || to.len() >= (n - 1) * inner + c0 + w));
    // SAFETY: as in `gather`.
    unsafe { scatter_avx(t, to, g, c) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn gather_avx(
    from: &[C32],
    t: &mut [C32],
    (n, inner, c0, w, pre): (usize, usize, usize, usize, usize),
) {
    let (p, q) = (from.as_ptr().cast::<f64>(), t.as_mut_ptr().cast::<f64>());
    let at = |r: usize| (r + pre) % n;
    let (nb, wb) = (n / 4 * 4, w / 4 * 4);
    for r in (0..n).step_by(4) {
        let d = at(r);
        let whole = r + 4 <= nb && d + 4 <= n;
        let ks = if whole { wb } else { 0 };
        for k in (0..ks).step_by(4) {
            let s = r * inner + c0 + k;
            // SAFETY: rows r..r+4 cols c0+k..+4 of `from`, tile rows k..k+4 cols d..d+4: in bounds.
            unsafe { block(p.add(s), inner, q.add(k * n + d), n, None) };
        }
        for rr in r..(r + 4).min(n) {
            for k in ks..w {
                t[k * n + at(rr)] = from[rr * inner + c0 + k];
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx")]
unsafe fn scatter_avx(
    t: &[C32],
    to: &mut [C32],
    (n, inner, c0, w, post): (usize, usize, usize, usize, usize),
    c: Option<f32>,
) {
    let (p, q) = (t.as_ptr().cast::<f64>(), to.as_mut_ptr().cast::<f64>());
    let row = |r: usize| ((r + post) % n) * inner + c0;
    let (nb, wb) = (n / 4 * 4, w / 4 * 4);
    for r in (0..n).step_by(4) {
        // Destination rows wrap at most once inside a block: whole blocks only when they do not.
        let whole = r + 4 <= nb && (r + post) % n + 4 <= n;
        let ks = if whole { wb } else { 0 };
        for k in (0..ks).step_by(4) {
            // SAFETY: tile rows k..k+4 cols r..r+4, destination rows row(r)..+4 (consecutive since
            // they do not wrap) cols c0+k..+4: in bounds.
            unsafe { block(p.add(k * n + r), n, q.add(row(r) + k), inner, c) };
        }
        for rr in r..(r + 4).min(n) {
            let at = row(rr);
            for k in ks..w {
                let v = t[k * n + rr];
                to[at + k] = c.map_or(v, |c| v * c);
            }
        }
    }
}

/// `b[j sb + i] = a[i sa + j] (* c)` for the 4 x 4 block of 64-bit lanes at `a` and `b`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn block(a: *const f64, sa: usize, b: *mut f64, sb: usize, c: Option<f32>) {
    use std::arch::x86_64::*;
    // SAFETY: the caller's bounds; AVX is enabled on every function this inlines into.
    unsafe {
        let r0 = _mm256_loadu_pd(a);
        let r1 = _mm256_loadu_pd(a.add(sa));
        let r2 = _mm256_loadu_pd(a.add(2 * sa));
        let r3 = _mm256_loadu_pd(a.add(3 * sa));
        let (t0, t1) = (_mm256_unpacklo_pd(r0, r1), _mm256_unpackhi_pd(r0, r1));
        let (t2, t3) = (_mm256_unpacklo_pd(r2, r3), _mm256_unpackhi_pd(r2, r3));
        let o = [
            _mm256_permute2f128_pd(t0, t2, 0x20),
            _mm256_permute2f128_pd(t1, t3, 0x20),
            _mm256_permute2f128_pd(t0, t2, 0x31),
            _mm256_permute2f128_pd(t1, t3, 0x31),
        ];
        for (j, o) in o.into_iter().enumerate() {
            let v = match c {
                Some(c) => _mm256_castps_pd(_mm256_mul_ps(_mm256_castpd_ps(o), _mm256_set1_ps(c))),
                None => o,
            };
            _mm256_storeu_pd(b.add(j * sb), v);
        }
    }
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn gather_avx(_: &[C32], _: &mut [C32], _: (usize, usize, usize, usize, usize)) {
    unreachable!("available() is false off x86_64")
}

#[cfg(not(target_arch = "x86_64"))]
unsafe fn scatter_avx(
    _: &[C32],
    _: &mut [C32],
    _: (usize, usize, usize, usize, usize),
    _: Option<f32>,
) {
    unreachable!("available() is false off x86_64")
}
