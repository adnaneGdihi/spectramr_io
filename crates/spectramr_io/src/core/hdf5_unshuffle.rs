//! The HDF5 unshuffle (planes back to interleaved elements) for 2-, 4- and 8-byte elements, 16
//! elements per step with SSE2 byte/word/dword unpacks (x86_64 baseline, no dispatch). It is a
//! byte permutation, so the output is bitwise the scalar transpose's (`hdf5_tests`); elements past
//! the last whole step of 16 are left to the caller's scalar loop.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Unshuffles the first `16 * (n / 16)` of the `n` elements of size `es` from `src` (`es` planes
/// of `n` bytes) into `dst`; returns how many it did (0 for another size or architecture).
pub(super) fn blocks(src: &[u8], dst: &mut [u8], es: usize, n: usize) -> usize {
    let steps = n / 16;
    if !matches!(es, 2 | 4 | 8) || src.len() < es * n || dst.len() < es * n {
        return 0;
    }
    #[cfg(target_arch = "x86_64")]
    {
        for s in 0..steps {
            let at = s * 16;
            // SAFETY: SSE2 is part of x86_64. Plane `b` is `src[b * n..(b + 1) * n]`, so the 16
            // bytes at `b * n + at` lie in it (`at + 16 <= n`); the `16 * es` bytes stored at
            // `at * es` lie in `dst` (`dst.len() >= es * n`). Loads and stores are unaligned.
            unsafe {
                let ld = |b: usize| _mm_loadu_si128(src.as_ptr().add(b * n + at).cast());
                let out = dst.as_mut_ptr().add(at * es).cast::<__m128i>();
                match es {
                    2 => {
                        let (a0, a1) = (ld(0), ld(1));
                        _mm_storeu_si128(out, _mm_unpacklo_epi8(a0, a1));
                        _mm_storeu_si128(out.add(1), _mm_unpackhi_epi8(a0, a1));
                    }
                    4 => {
                        let (b0, b1) = (
                            _mm_unpacklo_epi8(ld(0), ld(1)),
                            _mm_unpackhi_epi8(ld(0), ld(1)),
                        );
                        let (b2, b3) = (
                            _mm_unpacklo_epi8(ld(2), ld(3)),
                            _mm_unpackhi_epi8(ld(2), ld(3)),
                        );
                        _mm_storeu_si128(out, _mm_unpacklo_epi16(b0, b2));
                        _mm_storeu_si128(out.add(1), _mm_unpackhi_epi16(b0, b2));
                        _mm_storeu_si128(out.add(2), _mm_unpacklo_epi16(b1, b3));
                        _mm_storeu_si128(out.add(3), _mm_unpackhi_epi16(b1, b3));
                    }
                    _ => {
                        let pair = |b: usize| {
                            let (x, y) = (ld(b), ld(b + 1));
                            (_mm_unpacklo_epi8(x, y), _mm_unpackhi_epi8(x, y))
                        };
                        let ((b0, b1), (b2, b3)) = (pair(0), pair(2));
                        let ((b4, b5), (b6, b7)) = (pair(4), pair(6));
                        // c: bytes 0-3 of elements 0-3, 4-7, 8-11, 12-15; d: bytes 4-7 of the same.
                        let c = [
                            _mm_unpacklo_epi16(b0, b2),
                            _mm_unpackhi_epi16(b0, b2),
                            _mm_unpacklo_epi16(b1, b3),
                            _mm_unpackhi_epi16(b1, b3),
                        ];
                        let d = [
                            _mm_unpacklo_epi16(b4, b6),
                            _mm_unpackhi_epi16(b4, b6),
                            _mm_unpacklo_epi16(b5, b7),
                            _mm_unpackhi_epi16(b5, b7),
                        ];
                        for k in 0..4 {
                            _mm_storeu_si128(out.add(2 * k), _mm_unpacklo_epi32(c[k], d[k]));
                            _mm_storeu_si128(out.add(2 * k + 1), _mm_unpackhi_epi32(c[k], d[k]));
                        }
                    }
                }
            }
        }
        steps * 16
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = steps;
        0
    }
}
