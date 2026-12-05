//! ITK's recursive Gaussian: the anti-aliasing sigmas against the owner's, thread independence,
//! the 4-voxel minimum, and the edge-extension property. Parity with SimpleITK is pinned in
//! `tests/unit/data/plane/test_resample.py`.

use super::super::super::transforms::warp::antialias_sigmas;
use super::super::interp::Grid;
use super::recursive::{RecursiveGaussian, smoothing_recursive_gaussian_threads};

fn grid(spacing: [f64; 3]) -> Grid {
    Grid {
        size: [8, 8, 8],
        origin: [0.0; 3],
        spacing,
        direction: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
    }
}

#[test]
fn sigmas_are_bitwise_the_owners() {
    // `Resample._get_sigmas(np.array([f]), [s])` for (input spacing, output spacing).
    let want: [(f64, f64, u64); 5] = [
        (1.0, 1.5, 4602224591879812926),
        (0.7, 0.7 * 2.0, 4602812792060942689),
        (1.3, 1.3 * 3.0, 4609711005935075023),
        (0.9375, 0.9375 * 2.6182818, 4606852459180950316),
        (2.5, 2.5 * 1.0000001, 4557393867154531632),
    ];
    for (s, t, bits) in want {
        let got = antialias_sigmas(&grid([s; 3]), &grid([t; 3]));
        assert_eq!(got.map(f64::to_bits), [bits; 3], "{s} -> {t}");
    }
    let same = antialias_sigmas(&grid([1.0, 2.0, 3.0]), &grid([0.5, 2.0, 3.0]));
    assert_eq!(same, [1e-9; 3]);
}

fn vol(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 2654435761) % 1000) as f32 / 37.0 - 13.0)
        .collect()
}

#[test]
fn smoothing_is_independent_of_the_thread_count() {
    let size = [13, 9, 21];
    let x = vol(13 * 9 * 21);
    let run = |threads| {
        let mut out = vec![0f32; x.len()];
        let (spacing, sigma) = ([0.8, 1.1, 2.0], [1.3, 1e-9, 2.4]);
        smoothing_recursive_gaussian_threads(&x, &mut out, size, spacing, sigma, threads).unwrap();
        out
    };
    let one = run(1);
    for t in [2, 3, 8] {
        assert_eq!(run(t), one, "{t} threads");
    }
}

#[test]
fn a_constant_line_stays_constant_and_short_axes_raise() {
    let f = RecursiveGaussian::new(2.0, 1.0).unwrap();
    let x = vec![3.0; 10];
    let mut out = vec![0.0; 10];
    f.filter_tile(&x, 1, &mut out, 10);
    assert!(out.iter().all(|v| (v - 3.0).abs() < 1e-12), "{out:?}");
    let mut dst = vec![0f32; 8 * 8 * 3];
    let e = smoothing_recursive_gaussian_threads(
        &vec![0f32; 8 * 8 * 3],
        &mut dst,
        [8, 8, 3],
        [1.0; 3],
        [1.0; 3],
        1,
    )
    .unwrap_err();
    assert!(e.to_string().contains("dimension 2 is less than 4"), "{e}");
    assert!(RecursiveGaussian::new(0.0, 1.0).is_err());
}
