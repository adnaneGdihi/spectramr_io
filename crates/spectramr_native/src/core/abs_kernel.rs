//! |z| of a complex64 array: the smallest kernel that exercises the whole data-plane recipe
//! (run-time SIMD dispatch, cache-sized chunks, thread-parallel, caller-owned output).

use multiversion::multiversion;
use num_complex::Complex32;
use rayon::prelude::*;

/// Elements per rayon task. 16 Ki complex64 (128 KiB in) + 16 Ki f32 (64 KiB out) = 192 KiB,
/// which fits a 256 KiB L2 (ASSUMED for the cluster CPUs -- confirm with `lscpu` there) so a chunk is read once from DRAM
/// and written once, never evicted mid-chunk.
pub const CHUNK: usize = 16 * 1024;

/// One chunk, compiled once per instruction set; the best supported variant is picked at
/// first call. `sqrt(re^2 + im^2)` (no `hypot`) so LLVM emits packed sqrt/FMA; it overflows
/// above ~1.8e19, far outside k-space range.
#[multiversion(targets("x86_64+avx512f+avx512vl", "x86_64+avx2+fma"))]
fn magnitude_chunk(src: &[Complex32], dst: &mut [f32]) {
    for (o, c) in dst.iter_mut().zip(src) {
        *o = (c.re * c.re + c.im * c.im).sqrt();
    }
}

/// Fill `dst` with `|src|`; the caller guarantees equal lengths.
pub fn magnitude_into(src: &[Complex32], dst: &mut [f32]) {
    dst.par_chunks_mut(CHUNK)
        .zip(src.par_chunks(CHUNK))
        .for_each(|(d, s)| magnitude_chunk(s, d));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_scalar_reference_across_chunk_boundaries() {
        let n = CHUNK * 2 + 37; // exercises the ragged tail chunk
        let src: Vec<Complex32> = (0..n)
            .map(|i| Complex32::new((i as f32).sin(), (i as f32 * 0.5).cos()))
            .collect();
        let mut dst = vec![0f32; n];
        magnitude_into(&src, &mut dst);
        for (c, o) in src.iter().zip(&dst) {
            let want = (c.re * c.re + c.im * c.im).sqrt();
            assert!((o - want).abs() <= 1e-6 * want.max(1.0));
        }
    }
}
