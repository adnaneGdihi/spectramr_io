//! The line engine against a per-element reference, boundary patterns, thread independence.

use super::*;

fn vol(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
        })
        .collect()
}

fn ext_pattern(n: usize, before: usize, after: usize, mode: ExtendMode) -> String {
    let abc = b"abcdefgh";
    extension(n, before, after, mode)
        .iter()
        .map(|e| e.map_or('k', |i| abc[i] as char))
        .collect()
}

#[test]
fn boundary_extensions_follow_scipy_patterns() {
    // The patterns in `ni_support.c`'s comments, extended past one period.
    assert_eq!(ext_pattern(4, 4, 4, ExtendMode::Reflect), "dcbaabcddcba");
    assert_eq!(
        ext_pattern(4, 8, 8, ExtendMode::Reflect),
        "abcddcbaabcddcbaabcd"
    );
    assert_eq!(ext_pattern(4, 3, 3, ExtendMode::Mirror), "dcbabcdcba");
    assert_eq!(ext_pattern(4, 6, 6, ExtendMode::Mirror), "abcdcbabcdcbabcd");
    assert_eq!(ext_pattern(4, 5, 5, ExtendMode::Wrap), "dabcdabcdabcda");
    assert_eq!(ext_pattern(4, 2, 2, ExtendMode::Nearest), "aaabcddd");
    assert_eq!(ext_pattern(4, 2, 2, ExtendMode::Constant(0.0)), "kkabcdkk");
    assert_eq!(ext_pattern(1, 3, 3, ExtendMode::Reflect), "aaaaaaa");
    assert_eq!(ext_pattern(1, 3, 3, ExtendMode::Mirror), "aaaaaaa");
}

/// `correlate1d` restated per element on one line, straight from `NI_Correlate1D`.
fn reference_line(x: &[f64], w: &[f64], mode: ExtendMode) -> Vec<f64> {
    let (s1, n) = (w.len() / 2, x.len());
    let s2 = w.len() - s1 - 1;
    let cval = if let ExtendMode::Constant(c) = mode {
        c
    } else {
        0.0
    };
    let e: Vec<f64> = extension(n, s1, s2, mode)
        .iter()
        .map(|v| v.map_or(cval, |i| x[i]))
        .collect();
    let sym = symmetry(w);
    (0..n)
        .map(|l| {
            let c = l + s1;
            if sym != 0 {
                let mut v = e[c] * w[s1];
                for j in (1..=s1).rev() {
                    let pair = if sym > 0 {
                        e[c - j] + e[c + j]
                    } else {
                        e[c - j] - e[c + j]
                    };
                    v += pair * w[s1 - j];
                }
                v
            } else {
                let mut v = e[c + s2] * w[s1 + s2];
                for k in 0..s1 + s2 {
                    v += e[c - s1 + k] * w[k];
                }
                v
            }
        })
        .collect()
}

#[test]
fn correlate1d_matches_the_per_line_reference_on_every_axis() {
    // Full, partial and boundary-crossing bundles; symmetric, antisymmetric and asymmetric taps.
    for shape in [[5usize, 19, 3], [3, 40, 32]] {
        each_case(shape);
    }
}

fn each_case(shape: [usize; 3]) {
    let x = vol(shape.iter().product(), 3);
    let weights = [
        gaussian_weights_scipy(1.3, 4.0).unwrap(),
        vec![0.2, -0.5, 1.0, 0.25],
        vec![-0.5, 0.0, 0.5],
        vec![0.1, 0.3, 1.0, -0.2, 0.4],
    ];
    for w in &weights {
        for mode in [
            ExtendMode::Reflect,
            ExtendMode::Mirror,
            ExtendMode::Nearest,
            ExtendMode::Wrap,
            ExtendMode::Constant(0.5),
        ] {
            for axis in 0..3 {
                let mut got = vec![0f32; x.len()];
                correlate1d_threads(Some(&x), &mut got, &shape, axis, w, mode, 3).unwrap();
                let g = lines::Geom::of(&shape, axis);
                for o in 0..g.outer {
                    for i in 0..g.inner {
                        let at = |p: usize| o * g.n * g.inner + p * g.inner + i;
                        let line: Vec<f64> = (0..g.n).map(|p| x[at(p)] as f64).collect();
                        let want = reference_line(&line, w, mode);
                        for p in 0..g.n {
                            assert_eq!(
                                got[at(p)].to_bits(),
                                (want[p] as f32).to_bits(),
                                "{mode:?} axis {axis}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn gaussian_is_bitwise_across_thread_counts_and_in_place_passes_round_to_f32() {
    let shape = [7usize, 33, 21];
    let x = vol(shape.iter().product(), 9);
    let mut one = vec![0f32; x.len()];
    gaussian_filter_threads(
        &x,
        &mut one,
        &shape,
        &[1.5, 0.7, 2.2],
        4.0,
        ExtendMode::Reflect,
        1,
    )
    .unwrap();
    for t in [2, 4, 7] {
        let mut many = vec![0f32; x.len()];
        gaussian_filter_threads(
            &x,
            &mut many,
            &shape,
            &[1.5, 0.7, 2.2],
            4.0,
            ExtendMode::Reflect,
            t,
        )
        .unwrap();
        assert!(
            one.iter()
                .zip(&many)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "threads {t}"
        );
    }
    // Same as three explicit passes through float32 buffers.
    let mut a = vec![0f32; x.len()];
    let mut b = vec![0f32; x.len()];
    correlate1d_threads(
        Some(&x),
        &mut a,
        &shape,
        0,
        &gaussian_weights_scipy(1.5, 4.0).unwrap(),
        ExtendMode::Reflect,
        1,
    )
    .unwrap();
    correlate1d_threads(
        Some(&a),
        &mut b,
        &shape,
        1,
        &gaussian_weights_scipy(0.7, 4.0).unwrap(),
        ExtendMode::Reflect,
        1,
    )
    .unwrap();
    correlate1d_threads(
        Some(&b),
        &mut a,
        &shape,
        2,
        &gaussian_weights_scipy(2.2, 4.0).unwrap(),
        ExtendMode::Reflect,
        1,
    )
    .unwrap();
    assert!(one.iter().zip(&a).all(|(p, q)| p.to_bits() == q.to_bits()));
}

#[test]
fn degenerate_shapes_and_skipped_axes() {
    // A depth-1 axis with radius 6 reflects onto itself: the axis is an identity (weights sum to 1
    // up to rounding), and a zero sigma skips the axis outright.
    let shape = [4usize, 5, 1];
    let x = vol(20, 1);
    let mut y = vec![0f32; 20];
    gaussian_filter_threads(
        &x,
        &mut y,
        &shape,
        &[0.0, 0.0, 1.5],
        4.0,
        ExtendMode::Reflect,
        2,
    )
    .unwrap();
    assert!(
        x.iter()
            .zip(&y)
            .all(|(a, b)| (a - b).abs() <= 1e-6 * a.abs().max(1.0))
    );
    gaussian_filter_threads(
        &x,
        &mut y,
        &shape,
        &[0.0, 0.0, 0.0],
        4.0,
        ExtendMode::Reflect,
        2,
    )
    .unwrap();
    assert_eq!(x, y);
    let mut e: Vec<f64> = vec![];
    gaussian_filter_threads::<f64>(
        &[],
        &mut e,
        &[0, 3],
        &[1.0, 1.0],
        4.0,
        ExtendMode::Reflect,
        2,
    )
    .unwrap();
    assert!(
        gaussian_filter_threads(&x, &mut y, &shape, &[1.0], 4.0, ExtendMode::Reflect, 1).is_err()
    );
    assert!(gaussian_weights_scipy(-1.0, 4.0).is_err());
    assert!(mode_of("bogus", 0.0).is_err());
}

#[test]
fn pairwise_sum_regroups_like_numpy() {
    let a: Vec<f64> = (0..300).map(|i| 1.0 / (i as f64 + 1.0)).collect();
    // Block structure: 300 -> 144 + 156 -> each <= 128? no: 156 -> 72 + 84.
    let manual = pairwise_sum(&a[..144]) + (pairwise_sum(&a[144..216]) + pairwise_sum(&a[216..]));
    assert_eq!(pairwise_sum(&a).to_bits(), manual.to_bits());
}

#[test]
fn non_finite_values_propagate_as_in_the_reference() {
    let shape = [4usize, 23, 5];
    let mut x = vol(shape.iter().product(), 9);
    x[7] = f32::NAN;
    x[200] = f32::INFINITY;
    x[333] = f32::NEG_INFINITY;
    let w = gaussian_weights_scipy(1.7, 4.0).unwrap();
    let same = |a: f32, b: f32| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan());
    for axis in 0..3 {
        let mut got = vec![0f32; x.len()];
        correlate1d_threads(Some(&x), &mut got, &shape, axis, &w, ExtendMode::Reflect, 1).unwrap();
        let g = lines::Geom::of(&shape, axis);
        for o in 0..g.outer {
            for i in 0..g.inner {
                let at = |p: usize| o * g.n * g.inner + p * g.inner + i;
                let line: Vec<f64> = (0..g.n).map(|p| x[at(p)] as f64).collect();
                let want = reference_line(&line, &w, ExtendMode::Reflect);
                for p in 0..g.n {
                    assert!(same(got[at(p)], want[p] as f32), "axis {axis}");
                }
            }
        }
        assert!(got.iter().any(|v| v.is_nan()) && got.iter().any(|v| v.is_finite()));
        let mut four = vec![0f32; x.len()];
        correlate1d_threads(
            Some(&x),
            &mut four,
            &shape,
            axis,
            &w,
            ExtendMode::Reflect,
            4,
        )
        .unwrap();
        assert!(
            got.iter()
                .zip(&four)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
}
