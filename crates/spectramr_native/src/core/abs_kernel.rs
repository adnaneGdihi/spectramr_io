//! |z| of a complex64 array: the smallest kernel that exercises the whole data-plane recipe
//! (run-time SIMD dispatch, cache-sized chunks, thread-parallel, caller-owned output). Threads
//! are scoped (`scoped_par::threads`), never the global rayon pool, so it is fork-safe.

use super::scoped_par;
use multiversion::multiversion;
use num_complex::Complex32;

/// Elements per chunk. 16 Ki complex64 (128 KiB in) + 16 Ki f32 (64 KiB out) = 192 KiB,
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

/// Fill `dst` with `|src|`; the caller guarantees equal lengths. Each thread takes one
/// contiguous run of whole chunks and walks it chunk by chunk; one chunk runs inline.
pub fn magnitude_into(src: &[Complex32], dst: &mut [f32]) -> Result<(), String> {
    let chunks = dst.len().div_ceil(CHUNK);
    let n = scoped_par::threads().map_err(|e| e.0)?.min(chunks).max(1);
    let run = chunks.div_ceil(n) * CHUNK;
    let walk = |s: &[Complex32], d: &mut [f32]| {
        for (d, s) in d.chunks_mut(CHUNK).zip(s.chunks(CHUNK)) {
            magnitude_chunk(s, d);
        }
    };
    if n == 1 {
        walk(src, dst);
        return Ok(());
    }
    std::thread::scope(|scope| {
        for (d, s) in dst.chunks_mut(run).zip(src.chunks(run)) {
            scope.spawn(move || walk(s, d));
        }
    });
    Ok(())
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
        magnitude_into(&src, &mut dst).unwrap();
        for (c, o) in src.iter().zip(&dst) {
            let want = (c.re * c.re + c.im * c.im).sqrt();
            assert!((o - want).abs() <= 1e-6 * want.max(1.0));
        }
    }
}
