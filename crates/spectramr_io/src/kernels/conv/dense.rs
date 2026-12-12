//! The crate's one dense 3-D correlation (a full `(ka, kb, kc)` kernel, not separable); a new
//! `conv3d` caller extends this module rather than adding another.
//!
//! Dense 3-D cross-correlation with zero padding: `dst[n, a, b, c] = Σ w[i, j, l]
//! src[n, a + i - ka/2, b + j - kb/2, c + l - kc/2]`, a tap outside the volume reading 0. That is
//! torch's `conv3d(.., padding=k // 2)` for odd `k` (torch's convolution is a correlation). Each
//! output accumulates the products in float64 in tap order `(i, j, l)` and rounds once to the
//! element type; a float32 product `w x` is exact in float64.
//!
//! Equivalence against torch's float32 `conv3d` (oneDNN or im2col + GEMM, which sums the `K`
//! products in float32 in an order of its choosing): with non-negative weights summing to 1 the
//! two differ by at most `K eps32 max|x|` (the float32 rounding of a `K`-term sum); callers state
//! the bound with their weights. Parallel over `(n, a)` planes, bitwise independent of the thread
//! count (each output's sum order is fixed). SIMD: the row update is a `multiversion` loop; Rust
//! never contracts it into an FMA, so every target gives the same bits. Peak memory: `dst` plus
//! one float64 `(B, C)` plane per thread.

use super::super::super::core::error::{Error, Result};
use super::super::super::core::scoped_par;
use super::super::math::Real;
use multiversion::multiversion;

#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn axpy<T: Real>(acc: &mut [f64], w: f64, x: &[T]) {
    for (a, &v) in acc.iter_mut().zip(x) {
        *a += w * v.to_f64();
    }
}

/// Source index `o + t - r` when inside `0..n`.
fn shifted(o: usize, t: usize, r: usize, n: usize) -> Option<usize> {
    (o + t).checked_sub(r).filter(|&s| s < n)
}

/// `dst = correlate(src, w)` over `dims = [N, A, B, C]` with the odd kernel `k = [ka, kb, kc]`
/// (`w` C-ordered `[ka, kb, kc]`), zero padded by `k / 2` on each side.
pub fn correlate3_zero_threads<T: Real>(
    src: &[T],
    dims: [usize; 4],
    w: &[f64],
    k: [usize; 3],
    dst: &mut [T],
    threads: usize,
) -> Result<()> {
    let [n, a, b, c] = dims;
    let total = n
        .checked_mul(a)
        .and_then(|v| v.checked_mul(b))
        .and_then(|v| v.checked_mul(c))
        .ok_or_else(|| Error::Value(format!("correlate3: {dims:?} overflows")))?;
    if k.iter().any(|&v| v % 2 == 0) || w.len() != k[0] * k[1] * k[2] {
        return Err(Error::Value(format!(
            "correlate3 takes an odd kernel size on each axis and its weights; got {k:?} with {} \
             weights",
            w.len()
        )));
    }
    if src.len() != total || dst.len() != total {
        return Err(Error::Value(format!(
            "correlate3: {dims:?} holds {total} elements; input {} output {}",
            src.len(),
            dst.len()
        )));
    }
    let plane = b * c;
    if plane == 0 || total == 0 {
        return Ok(());
    }
    let [ra, rb, rc] = [k[0] / 2, k[1] / 2, k[2] / 2];
    let t = scoped_par::threads_for(std::mem::size_of_val(dst), threads);
    scoped_par::try_for_each_run(dst, plane, t, |first, run| -> Result<()> {
        let mut acc = vec![0f64; plane];
        for (p, out) in run.chunks_exact_mut(plane).enumerate() {
            let (ni, ai) = ((first + p) / a, (first + p) % a);
            acc.fill(0.0);
            for i in 0..k[0] {
                let Some(sa) = shifted(ai, i, ra, a) else {
                    continue;
                };
                let slab = &src[(ni * a + sa) * plane..][..plane];
                for j in 0..k[1] {
                    for l in 0..k[2] {
                        let wt = w[(i * k[1] + j) * k[2] + l];
                        // Output columns whose source column `c + l - rc` is inside the row.
                        let lo = rc.saturating_sub(l);
                        let hi = (c + rc).saturating_sub(l).min(c);
                        if lo >= hi {
                            continue;
                        }
                        for bi in 0..b {
                            let Some(sb) = shifted(bi, j, rb, b) else {
                                continue;
                            };
                            let row = &slab[sb * c..][..c];
                            axpy(&mut acc[bi * c + lo..bi * c + hi], wt, &row[lo + l - rc..]);
                        }
                    }
                }
            }
            for (o, &v) in out.iter_mut().zip(&acc) {
                *o = crate::kernels::math::canon::canon(T::from_f64(v));
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The definition, one output at a time.
    fn reference(src: &[f32], dims: [usize; 4], w: &[f64], k: [usize; 3]) -> Vec<f32> {
        let [n, a, b, c] = dims;
        let mut out = vec![0f32; src.len()];
        for (q, o) in out.iter_mut().enumerate() {
            let (ni, ai, bi, ci) = (q / (a * b * c), q / (b * c) % a, q / c % b, q % c);
            let mut s = 0f64;
            for i in 0..k[0] {
                for j in 0..k[1] {
                    for l in 0..k[2] {
                        let (Some(x), Some(y), Some(z)) = (
                            shifted(ai, i, k[0] / 2, a),
                            shifted(bi, j, k[1] / 2, b),
                            shifted(ci, l, k[2] / 2, c),
                        ) else {
                            continue;
                        };
                        s += w[(i * k[1] + j) * k[2] + l]
                            * f64::from(src[((ni * a + x) * b + y) * c + z]);
                    }
                }
            }
            *o = s as f32;
            let _ = n;
        }
        out
    }

    #[test]
    fn matches_the_definition_on_every_thread_count() {
        for (dims, k) in [
            ([2, 5, 4, 6], [3, 3, 3]),
            ([1, 2, 7, 3], [5, 1, 5]),
            ([3, 1, 1, 1], [3, 3, 3]),
        ] {
            let len: usize = dims.iter().product();
            let src: Vec<f32> = (0..len)
                .map(|i| ((i * 37 % 11) as f32 - 5.0) * 0.37)
                .collect();
            let w: Vec<f64> = (0..k.iter().product::<usize>())
                .map(|i| 0.1 + i as f64 * 0.01)
                .collect();
            let want = reference(&src, dims, &w, k);
            for t in [1, 2, 4] {
                let mut got = vec![0f32; len];
                correlate3_zero_threads(&src, dims, &w, k, &mut got, t).unwrap();
                assert_eq!(got, want, "{dims:?} {k:?} {t}");
            }
        }
    }

    #[test]
    fn refuses_even_kernels_and_wrong_lengths() {
        let mut d = vec![0f32; 8];
        assert!(
            correlate3_zero_threads(&[0f32; 8], [1, 2, 2, 2], &[1.0; 8], [2, 2, 2], &mut d, 1)
                .is_err()
        );
        assert!(
            correlate3_zero_threads(&[0f32; 7], [1, 2, 2, 2], &[1.0], [1, 1, 1], &mut d, 1)
                .is_err()
        );
        let mut e: Vec<f32> = vec![];
        correlate3_zero_threads(&[], [1, 0, 3, 3], &[1.0; 27], [3, 3, 3], &mut e, 4).unwrap();
    }
}
