//! Unit checks of `grid_sample.rs`; parity with torch is `tests/test_grid_sample.py`.

use super::*;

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
