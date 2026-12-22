//! Unit checks of `grid_sample.rs`; parity with torch is `tests/test_grid_sample.py`.

use super::*;
use num_complex::Complex;

#[test]
fn identity_grid_with_align_corners_returns_the_plane() {
    let (h, w) = (5, 4);
    let src: Vec<f32> = (0..h * w).map(|i| i as f32 * 0.25 - 1.0).collect();
    let lin = |n: usize, i: usize| -1.0 + 2.0 * i as f32 / (n - 1) as f32;
    let grid: Vec<f32> = (0..h)
        .flat_map(|y| (0..w).flat_map(move |x| [lin(w, x), lin(h, y)]))
        .collect();
    for pad in [Padding::Zeros, Padding::Border] {
        let mut dst = vec![0f32; h * w];
        grid_sample_2d(&src, [1, 1, h, w], &grid, [h, w], &mut dst, pad, true, 1).unwrap();
        for (a, b) in dst.iter().zip(&src) {
            assert!((a - b).abs() < 1e-6, "{a} {b}");
        }
    }
}

#[test]
fn outside_reads_zero_or_the_edge_and_thread_count_is_bitwise() {
    let (n, c, h, w) = (2, 3, 7, 6);
    let src: Vec<f32> = (0..n * c * h * w)
        .map(|i| (i as f32 * 0.37).sin())
        .collect();
    let grid: Vec<f32> = (0..n * 9 * 5 * 2)
        .map(|i| (i as f32 * 0.731).sin() * 1.6)
        .collect();
    for pad in [Padding::Zeros, Padding::Border] {
        for ac in [false, true] {
            let run = |t| {
                let mut d = vec![0f32; n * c * 45];
                grid_sample_2d(&src, [n, c, h, w], &grid, [9, 5], &mut d, pad, ac, t).unwrap();
                d
            };
            let one = run(1);
            assert!(one.iter().all(|v| v.is_finite()));
            assert_eq!(one, run(4));
        }
    }
    let mut d = [0f32; 1];
    grid_sample_2d(
        &[1.0; 4],
        [1, 1, 2, 2],
        &[5.0, 5.0],
        [1, 1],
        &mut d,
        Padding::Zeros,
        true,
        1,
    )
    .unwrap();
    assert_eq!(d[0], 0.0);
    grid_sample_2d(
        &[3.0; 4],
        [1, 1, 2, 2],
        &[5.0, 5.0],
        [1, 1],
        &mut d,
        Padding::Border,
        true,
        1,
    )
    .unwrap();
    assert_eq!(d[0], 3.0);
    grid_sample_2d(
        &[3.0; 4],
        [1, 1, 2, 2],
        &[f32::NAN, 0.0],
        [1, 1],
        &mut d,
        Padding::Border,
        false,
        1,
    )
    .unwrap();
    // torch clamps a NaN coordinate to 0 under border padding.
    assert_eq!(d[0], 3.0);
}

#[test]
fn a_finite_coordinate_past_i64_reads_zero_without_overflow() {
    // `x as i64` saturates at i64::MAX; the east tap must not overflow past it.
    let src = [1.0f32; 4];
    let grid = [1e30f32, 1e30, -1e30, 1e30];
    let mut dst = [7.0f32; 2];
    grid_sample_2d(
        &src,
        [1, 1, 2, 2],
        &grid,
        [1, 2],
        &mut dst,
        Padding::Zeros,
        true,
        1,
    )
    .unwrap();
    assert_eq!(dst, [0.0, 0.0]);
}

/// Above `PAR_MIN_BYTES` (`c * out * size_of::<T>() > 1 MiB`): the row-parallel path runs.
fn big<T: F32Parts + PartialEq + std::fmt::Debug>(make: impl Fn(f32) -> T) {
    let mut seed = 0x2545_f491u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed as f32 / u32::MAX as f32 * 2.2 - 1.1
    };
    let (c, h, w) = (5usize, 256usize, 256usize);
    let src: Vec<T> = (0..c * h * w).map(|_| make(next())).collect();
    let grid: Vec<f32> = (0..h * w * 2).map(|_| next()).collect();
    let run = |t| {
        let mut d = vec![T::default(); c * h * w];
        grid_sample_2d(
            &src,
            [1, c, h, w],
            &grid,
            [h, w],
            &mut d,
            Padding::Zeros,
            false,
            t,
        )
        .unwrap();
        d
    };
    assert_eq!(run(1), run(4));
    let (c, d3, h3, w3) = (5usize, 4usize, 128usize, 128usize);
    let src: Vec<T> = (0..c * d3 * h3 * w3).map(|_| make(next())).collect();
    let grid: Vec<f32> = (0..d3 * h3 * w3 * 3).map(|_| next()).collect();
    let run3 = |t| {
        let mut d = vec![T::default(); c * d3 * h3 * w3];
        let dims = [1, c, d3, h3, w3];
        grid_sample_3d(
            &src,
            dims,
            &grid,
            [d3, h3, w3],
            &mut d,
            Padding::Border,
            true,
            t,
        )
        .unwrap();
        d
    };
    assert_eq!(run3(1), run3(4));
}

#[test]
fn a_parallel_sized_call_is_the_same_at_one_and_four_threads() {
    big(|v| v);
    big(|v| Complex::new(v, -v));
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// The dispatched sampler (AVX2 where the CPU has it) at several thread counts against the taps
/// evaluated one by one, for the batch `[n, c, h, w]` and `ho * wo` points a sample.
fn against_the_scalar_taps(dims: [usize; 4], [ho, wo]: [usize; 2], reach: f32) {
    let [n, c, h, w] = dims;
    let mut seed = 0x9e37_79b9u32;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / (1 << 23) as f32 - 1.0
    };
    let mut src: Vec<f32> = (0..2 * n * c * h * w).map(|_| next()).collect();
    if src.len() > 40 {
        (src[3], src[17], src[29]) = (f32::NAN, f32::INFINITY, -0.0);
    }
    let mut grid: Vec<f32> = (0..n * ho * wo * 2).map(|_| next() * reach).collect();
    let odd = [
        f32::NAN,
        -f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        1e10,
        -1e10,
        1e30,
        -1e30,
    ];
    let odd = odd.into_iter().chain([1.0, -1.0, 0.0, -0.0, 5e8, -5e8]);
    for (k, v) in odd.enumerate().take(grid.len() / 13) {
        grid[k * 13] = v;
    }
    let pairs: Vec<Complex<f32>> = src.chunks(2).map(|p| Complex::new(p[0], p[1])).collect();
    let (plane, out) = (h * w, ho * wo);
    for pad in [Padding::Zeros, Padding::Border] {
        for ac in [false, true] {
            let scalar = run::Bilinear {
                ax: Axis::new(w, pad, ac),
                ay: Axis::new(h, pad, ac),
                w,
                #[cfg(target_arch = "x86_64")]
                simd: false,
            };
            let real = &src[..n * c * plane];
            let mut want = vec![0f32; n * c * out];
            run::run(&scalar, real, [n, c, plane], &grid, out, &mut want, 1);
            let mut want_c = vec![Complex::default(); n * c * out];
            run::run(&scalar, &pairs, [n, c, plane], &grid, out, &mut want_c, 1);
            for t in [1, 2, 3, 7] {
                let mut d = vec![0f32; n * c * out];
                grid_sample_2d(real, dims, &grid, [ho, wo], &mut d, pad, ac, t).unwrap();
                assert_eq!(bits(&want), bits(&d), "{dims:?} {pad:?} {ac} {t}");
                let mut d = vec![Complex::default(); n * c * out];
                grid_sample_2d(&pairs, dims, &grid, [ho, wo], &mut d, pad, ac, t).unwrap();
                let flat = |v: &[Complex<f32>]| -> Vec<u32> {
                    v.iter()
                        .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                        .collect()
                };
                assert_eq!(flat(&want_c), flat(&d), "complex {dims:?} {pad:?} {ac} {t}");
            }
        }
    }
}

#[test]
fn the_vector_path_is_the_scalar_taps_bitwise() {
    for (dims, out) in [
        ([1, 1, 1, 1], [3, 5]),
        ([1, 1, 1, 9], [1, 7]),
        ([2, 1, 9, 1], [8, 1]),
        ([3, 2, 7, 6], [9, 5]),
        ([2, 5, 33, 17], [31, 19]),
        ([1, 3, 64, 64], [64, 64]),
    ] {
        for reach in [0.9, 1.3, 40.0] {
            against_the_scalar_taps(dims, out, reach);
        }
    }
}

#[test]
fn a_batch_cut_inside_its_samples_is_the_scalar_taps_bitwise() {
    // Past the parallel threshold, with 2, 3 and 7 runs that begin and end inside a sample.
    against_the_scalar_taps([5, 3, 97, 83], [101, 89], 1.1);
    against_the_scalar_taps([64, 1, 40, 41], [43, 37], 1.1);
}
