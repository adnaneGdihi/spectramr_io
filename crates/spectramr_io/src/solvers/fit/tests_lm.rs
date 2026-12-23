//! The Levenberg-Marquardt rows and the diffusion tensor through the public solve.

use super::super::check::hard;
use super::super::run_cpu::{Data, Slices, solve};
use super::super::space::{C32, Given};
use super::tests::shape;
use crate::core::error::Result;
use crate::core::meta::Meta;
use std::f64::consts::TAU;

const NONE: [(&str, Meta); 0] = [];

/// Each output of one item of `(e, pixels)` samples, by name.
fn fit(
    name: &str,
    (e, hw): (usize, usize),
    y: &[C32],
    arrays: &[(&str, Vec<usize>, &[f32])],
    params: &[(&str, Meta)],
) -> Result<impl Fn(&str) -> Vec<f64> + use<>> {
    let dims: Vec<(&str, Vec<usize>)> = arrays.iter().map(|a| (a.0, a.1.clone())).collect();
    let s = shape(1, e, (1, hw), &dims);
    let params: Vec<(String, Meta)> = (params.iter())
        .map(|(n, v)| (n.to_string(), v.clone()))
        .collect();
    let method = super::super::check::solver(name)?;
    let p = hard(method, &s, &params)?;
    let mut out: Vec<Vec<C32>> = (method.output_dims(&s, &p)?.iter())
        .map(|d| vec![C32::default(); d.iter().product::<usize>()])
        .collect();
    let names: Vec<&str> = method.listed(&p).map(|o| o.name).collect();
    let mask = vec![1.0; hw];
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask: &mask,
        x_init: None,
        x_ref: None,
        arrays: arrays.iter().map(|a| Data::Real(a.2)).collect(),
    };
    let views = out.iter_mut().map(|v| &mut v[..]).collect();
    solve(name, &s, &p, &a, views, 2)?;
    Ok(move |n: &str| {
        let k = names.iter().position(|m| *m == n).unwrap();
        out[k].iter().map(|v| f64::from(v.re)).collect()
    })
}

/// `(e, pixels)` echoes `100 exp((-r2 + i 2 pi f) t)`, `f` in Hz per pixel.
fn echoes(te: &[f32], r2: f64, f: &[f64]) -> Vec<C32> {
    (te.iter())
        .flat_map(|&t| {
            f.iter().map(move |&f| {
                let (size, t) = (100.0 * (-r2 * f64::from(t)).exp(), f64::from(t));
                let (sin, cos) = (TAU * f * 1e-3 * t).sin_cos();
                C32::new((size * cos) as f32, (size * sin) as f32)
            })
        })
        .collect()
}

#[test]
fn unequal_echoes_find_a_field_beyond_the_closest_pair() {
    let te = [2.0f32, 4.0, 7.0, 12.0, 20.0];
    // The closest pair wraps at 250 Hz.
    let f = [-400.0, -260.0, 0.0, 100.0, 300.0, 460.0];
    let y = echoes(&te, 0.04, &f);
    let out = fit("r2star_b0_lm", (5, 6), &y, &[("te", vec![5], &te)], &NONE).unwrap();
    for (got, want) in out("b0").iter().zip(f) {
        assert!((got - want).abs() < 0.01, "{got} against {want}");
    }
    assert!(out("r2star").iter().all(|r| (r - 0.04).abs() < 1e-5));
    assert!(out("valid").iter().all(|v| *v == 1.0));
}

#[test]
fn a_zero_echo_a_bound_and_the_iteration_limit_are_told_apart() {
    let te = [2.0f32, 4.0, 6.0, 8.0];
    let mut y = echoes(&te, 0.05, &[40.0, 40.0]);
    // Pixel 1 loses its third echo; pixel 0 keeps every one.
    y[5] = C32::default();
    let arrays: [(&str, Vec<usize>, &[f32]); 1] = [("te", vec![4], &te)];
    let out = fit("r2star_b0_lm", (4, 2), &y, &arrays, &NONE).unwrap();
    assert_eq!(out("reason"), vec![0.0, 1.0]);
    assert!(out("r2star")[1].is_nan() && out("valid")[1] == 0.0);
    let bound = [("r2star_max", Meta::Float(0.01))];
    let out = fit("r2star_b0_lm", (4, 2), &y, &arrays, &bound).unwrap();
    assert_eq!(out("reason")[0], 2.0);
    let short = [("max_iter", Meta::Int(1)), ("gtol", Meta::Float(1e-300))];
    let mut noisy = y.clone();
    noisy[2].re += 5.0;
    let out = fit("r2star_b0_lm", (4, 2), &noisy, &arrays, &short).unwrap();
    assert_eq!((out("reason")[0], out("iterations")[0]), (5.0, 1.0));
}

#[test]
fn two_angles_leave_no_variance() {
    let fa = [3.0f32, 17.0];
    let e1 = (-15.0f64 / 1200.0).exp();
    let y: Vec<C32> = (fa.iter())
        .map(|a| {
            let (sin, cos) = f64::from(*a).to_radians().sin_cos();
            C32::new((1000.0 * sin * (1.0 - e1) / (1.0 - e1 * cos)) as f32, 0.0)
        })
        .collect();
    let p = [("tr", Meta::Float(15.0)), ("variance", Meta::Bool(true))];
    let out = fit("t1_vfa_lm", (2, 1), &y, &[("flip_angle", vec![2], &fa)], &p).unwrap();
    assert!((out("t1")[0] - 1200.0).abs() < 0.5);
    assert!(out("t1_var")[0].is_nan() && out("m0_var")[0].is_nan());
}

#[test]
fn a_flat_diffusion_series_has_no_anisotropy_and_an_invalid_tensor_is_nan() {
    let b = [0.0f32, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0, 1000.0];
    let s = std::f32::consts::FRAC_1_SQRT_2;
    let g = [
        0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, s, s, 0.0, s, 0.0, s, 0.0, s, s,
    ];
    // Pixel 0 does not decay; pixel 1 grows with b.
    let y: Vec<C32> = (b.iter())
        .flat_map(|&b| {
            [
                C32::new(100.0, 0.0),
                C32::new(100.0 * (b * 1e-3).exp(), 0.0),
            ]
        })
        .collect();
    let arrays: [(&str, Vec<usize>, &[f32]); 2] =
        [("b_values", vec![7], &b), ("directions", vec![7, 3], &g)];
    let out = fit("dti_wls", (7, 2), &y, &arrays, &NONE).unwrap();
    assert_eq!(out("fa")[0], 0.0);
    assert_eq!(out("valid"), vec![1.0, 0.0]);
    assert!(out("md")[1].is_nan() && out("s0")[1].is_nan() && out("residual")[1].is_nan());
}
