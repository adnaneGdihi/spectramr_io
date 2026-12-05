//! Interpolation invariants that need no SimpleITK (its parity is in native/tests/test_interp.py).

use super::grid::{itk_floor, itk_round};
use super::svd::inverse;
use super::*;

fn grid(size: [usize; 3], spacing: [f64; 3], origin: [f64; 3], flip: bool) -> Grid {
    let s = if flip { -1.0 } else { 1.0 };
    Grid {
        size,
        origin,
        spacing,
        direction: [[s, 0.0, 0.0], [0.0, s, 0.0], [0.0, 0.0, 1.0]],
    }
}

fn vol(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 7919) % 101) as f32 * 0.03 - 1.0)
        .collect()
}

#[test]
fn itk_rounding_is_round_half_up_and_floor() {
    for (x, r, f) in [
        (0.5, 1, 0),
        (-0.5, 0, -1),
        (1.5, 2, 1),
        (-1.5, -1, -2),
        (2.0, 2, 2),
        (-0.0, 0, 0),
    ] {
        assert_eq!((itk_round(x), itk_floor(x)), (r, f), "{x}");
    }
}

#[test]
fn permutation_inverse_is_exact() {
    let m = [[0.0, -1.2, 0.0], [0.7, 0.0, 0.0], [0.0, 0.0, 3.0]];
    let p = inverse(&m).unwrap();
    assert_eq!(
        p,
        [
            [0.0, 1.0 / 0.7, 0.0],
            [1.0 / -1.2, 0.0, 0.0],
            [0.0, 0.0, 1.0 / 3.0]
        ]
    );
    assert!(inverse(&[[0.0; 3]; 3]).is_err());
}

/// Direction bits, spacing, and the bits of ITK's inverse.
type InverseCase = ([u64; 9], [f64; 3], [[u64; 3]; 3]);

#[test]
fn oblique_inverse_is_bitwise_itks() {
    // Direction bits and `TransformPhysicalPointToContinuousIndex(e_c)` (origin 0) from SimpleITK.
    let cases: [InverseCase; 2] = [
        (
            [
                4606636336744359351,
                13823220754524211851,
                0,
                4599848717669436043,
                4606636336744359351,
                0,
                0,
                0,
                4607182418800017408,
            ],
            [0.9, 1.1, 1.7],
            [
                [4607379439838804099, 4600535061864050503, 0],
                [13822659200183163659, 4605867144271715448, 0],
                [0, 0, 4603473572048065235],
            ],
        ),
        (
            [
                13827827469602555570,
                13827901880374744700,
                4593741534800796374,
                4596156468071777592,
                13823459743221528211,
                13829780463365469286,
                4604391018801708575,
                13827066029019494197,
                4600610388336938706,
            ],
            [0.7, 1.3, 2.9],
            [
                [
                    13830518989546485571,
                    4598663368333078895,
                    4607054932768750926,
                ],
                [
                    13826435428688277206,
                    13821979107887179024,
                    13825534076187207844,
                ],
                [
                    4586469116912016434,
                    13822721730541934875,
                    4593953377820902864,
                ],
            ],
        ),
    ];
    for (d, s, want) in cases {
        let m: [[f64; 3]; 3] =
            std::array::from_fn(|r| std::array::from_fn(|c| f64::from_bits(d[3 * r + c]) * s[c]));
        let got = inverse(&m).unwrap().map(|row| row.map(f64::to_bits));
        assert_eq!(got, want);
    }
}

#[test]
fn names_raise_for_the_unported_interpolators() {
    assert_eq!(interp_of("cubic").unwrap(), Interp::BSpline);
    assert!(
        interp_of("lanczos")
            .unwrap_err()
            .to_string()
            .contains("not implemented")
    );
    assert!(interp_of("Linear").is_err());
}

#[test]
fn every_interpolator_is_bitwise_across_thread_counts() {
    let gi = grid([9, 13, 7], [1.2, 0.9, 2.0], [3.0, -2.0, 5.0], true);
    let go = grid([14, 19, 11], [0.8, 0.6, 1.3], [3.5, -1.0, 4.0], true);
    let src = vol(2 * 9 * 13 * 7);
    let chain = [grid::affine_py_inverse(
        [1.1, 0.9, 1.0],
        [0.1, -0.2, 0.3],
        [1.0, 0.0, -2.0],
        [-8.0, 3.0, 11.0],
    )];
    for interp in [Interp::Nearest, Interp::Linear, Interp::BSpline] {
        let mut one = vec![0f32; 2 * 14 * 19 * 11];
        resample_threads(&src, &gi, &mut one, &go, 2, &chain, interp, -7.0, 1).unwrap();
        assert!(one.contains(&-7.0), "some voxels fall outside");
        for t in [3, 8] {
            let mut many = vec![0f32; one.len()];
            resample_threads(&src, &gi, &mut many, &go, 2, &chain, interp, -7.0, t).unwrap();
            assert!(
                one.iter()
                    .zip(&many)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{interp:?} {t}"
            );
        }
    }
}

#[test]
fn integer_images_keep_their_values_on_their_own_grid() {
    let g = grid([5, 6, 4], [1.0; 3], [0.0; 3], false);
    let src: Vec<i16> = (0..120).map(|i| (i % 7) as i16 - 3).collect();
    for interp in [Interp::Nearest, Interp::Linear] {
        let mut dst = vec![0i16; 120];
        resample_threads(&src, &g, &mut dst, &g, 1, &[], interp, 0.0, 2).unwrap();
        assert_eq!(src, dst, "{interp:?}");
    }
}

#[test]
fn the_bspline_passes_through_the_samples() {
    // An interpolating spline: at integer indices the prefiltered sum returns the data (to ~1e-13).
    let size = [6usize, 17, 1];
    let src: Vec<f64> = vol(6 * 17).iter().map(|&v| v as f64).collect();
    let mut coef = vec![0f64; src.len()];
    prefilter::coefficients(&src, size, &mut coef, 3);
    let c = sample::Vol { data: &coef, size };
    for i in 0..6 {
        for j in 0..17 {
            let v = sample::bspline(&c, [i as f64, j as f64, 0.0]);
            assert!((v - src[i * 17 + j]).abs() < 1e-12, "{i} {j}: {v}");
        }
    }
}

#[test]
fn bspline_control_grid_of_an_axis_aligned_image() {
    // LPS-flipped x and y: the domain origin is the bounding-box minimum corner, the grid axes
    // point along +x, +y, +z, one spacing before the widened domain.
    let g = grid([10, 8, 1], [2.0, 1.0, 3.0], [5.0, 4.0, -1.0], true);
    let c = bspline_field::control_grid(&g, [4, 4, 1]).unwrap();
    assert_eq!(c.size, [7, 7, 4]);
    let ext = [10.25 * 2.0, 8.25 * 1.0, 1.25 * 3.0];
    for a in 0..3 {
        assert_eq!(c.spacing[a], ext[a] / [4.0, 4.0, 1.0][a]);
    }
    assert_eq!(
        c.direction,
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    );
    assert!(bspline_field::Field::new(&c, &[0.0; 3]).is_err());
    // Zero coefficients: the identity map, so the warp equals a same-grid resample.
    let coef = vec![0f64; 7 * 7 * 4 * 3];
    let src = vol(80);
    let (mut a, mut b) = (vec![0f32; 80], vec![0f32; 80]);
    warp_bspline_threads(&src, &g, &mut a, 1, &c, &coef, Interp::Linear, 0.0, 2).unwrap();
    resample_threads(&src, &g, &mut b, &g, 1, &[], Interp::Linear, 0.0, 1).unwrap();
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() < 1e-6));
}

#[test]
fn degenerate_inputs() {
    let g = grid([3, 3, 3], [1.0; 3], [0.0; 3], false);
    let e = grid([0, 3, 3], [1.0; 3], [0.0; 3], false);
    let mut out = vec![1f32; 27];
    resample_threads::<f32>(&[], &e, &mut out, &g, 1, &[], Interp::Linear, 2.5, 1).unwrap();
    assert!(out.iter().all(|&v| v == 2.5));
    let mut none: Vec<f32> = vec![];
    resample_threads(&vol(27), &g, &mut none, &e, 1, &[], Interp::Linear, 0.0, 1).unwrap();
    assert!(resample_threads(&vol(26), &g, &mut out, &g, 1, &[], Interp::Linear, 0.0, 1).is_err());
    let bad = grid([3, 3, 3], [0.0, 1.0, 1.0], [0.0; 3], false);
    assert!(
        resample_threads(&vol(27), &bad, &mut out, &g, 1, &[], Interp::Linear, 0.0, 1).is_err()
    );
    // A NaN voxel weighted zero does not leak (ITK skips the lerp).
    let mut s = vol(27);
    s[1] = f32::NAN;
    resample_threads(&s, &g, &mut out, &g, 1, &[], Interp::Linear, 0.0, 1).unwrap();
    assert!(!out[0].is_nan());
}

#[test]
fn non_finite_volumes_and_geometry_never_panic() {
    let g = grid([6, 7, 5], [1.0, 1.0, 1.0], [0.0, 0.0, 0.0], false);
    let mut src = vol(6 * 7 * 5);
    src[40] = f32::NAN;
    src[100] = f32::INFINITY;
    for interp in [Interp::Nearest, Interp::Linear, Interp::BSpline] {
        let mut one = vec![0f32; src.len()];
        resample_threads(&src, &g, &mut one, &g, 1, &[], interp, 0.0, 1).unwrap();
        // As SimpleITK: the IIR prefilter spreads one NaN to every B-spline coefficient, and the
        // float32 output clamps +inf to FLT_MAX.
        let nan = one.iter().filter(|v| v.is_nan()).count();
        let inf = one.iter().filter(|v| v.is_infinite()).count();
        let want = if interp == Interp::BSpline {
            (src.len(), 0)
        } else {
            (1, 0)
        };
        assert_eq!((nan, inf), want, "{interp:?}");
        let mut four = vec![0f32; src.len()];
        resample_threads(&src, &g, &mut four, &g, 1, &[], interp, 0.0, 4).unwrap();
        assert!(
            one.iter()
                .zip(&four)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
    }
    let src = vol(6 * 7 * 5);
    let mut bad = Vec::new();
    for v in [f64::NAN, f64::INFINITY] {
        bad.push(Grid {
            origin: [v, 0.0, 0.0],
            ..g
        });
        bad.push(Grid {
            spacing: [1.0, v, 1.0],
            ..g
        });
        let mut d = g.direction;
        d[1][2] = v;
        bad.push(Grid { direction: d, ..g });
    }
    bad.push(Grid {
        direction: [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        ..g
    });
    for b in &bad {
        for (i, o) in [(b, &g), (&g, b)] {
            let mut out = vec![0f32; src.len()];
            let r = resample_threads(&src, i, &mut out, o, 1, &[], Interp::Linear, -7.0, 2);
            assert!(r.is_err() || out.iter().all(|v| *v == -7.0 || v.is_finite()));
        }
    }
    let mut a = grid::affine_py_inverse([1.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
    a.m[0][1] = f64::NAN;
    let mut out = vec![0f32; src.len()];
    resample_threads(&src, &g, &mut out, &g, 1, &[a], Interp::BSpline, -7.0, 2).unwrap();
    assert!(out.iter().all(|v| *v == -7.0), "a NaN map samples outside");
}
