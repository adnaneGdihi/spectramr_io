//! `sfc_keys_conformal.rs`: `|Phi'|` against a central difference of the Python maps' formulas, the
//! shapes and dtypes, every refusal, and planted wrong formulas the comparison must reject.

use super::super::super::core::error::Error;
use super::super::super::sample::args::Args;
use super::super::super::sample::array::Array;
use super::super::super::sample::subject::{Entry, Meta, Subject};
use super::super::stage::{Stage, StageSpec};
use super::super::testkit::ctx;
use super::sfc_keys::SfcKeys;
use super::sfc_keys_conformal::{Conformal, ConformalMap, disk_axis};
use num_complex::Complex;

fn stage(map: ConformalMap, dc_alpha: f64) -> SfcKeys {
    SfcKeys {
        jacobian: true,
        grid: false,
        design: false,
        scanner: false,
        site: false,
        field_strength: false,
        field_default: None,
        n_timepoints: 32,
        conformal: Some(Conformal { map, dc_alpha }),
    }
}

fn mobius() -> ConformalMap {
    ConformalMap::Mobius {
        re: 0.3,
        im: -0.2,
        theta: 0.7,
    }
}

fn sample(shape: &[usize], extra: Vec<(&str, Entry<'static>)>) -> Subject<'static> {
    let n: usize = shape.iter().product();
    let mut e = vec![(
        "input".to_owned(),
        Entry::Array {
            data: Array::owned(shape, vec![0f32; n]).unwrap(),
            bool: false,
        },
    )];
    e.extend(extra.into_iter().map(|(k, v)| (k.to_owned(), v)));
    Subject::fields(e)
}

fn jac(k: &SfcKeys, shape: &[usize]) -> Result<Vec<f64>, Error> {
    let mut s = sample(shape, vec![]);
    k.apply(&mut s, &mut ctx(false, 1))?;
    let (a, _) = s.array("conformal_jacobian").unwrap();
    assert_eq!(a.shape(), [shape[0], 1, shape[2], shape[3]]);
    Ok(a.view::<f32>()
        .unwrap()
        .iter()
        .map(|&v| f64::from(v))
        .collect())
}

/// `|Phi'|` by a central difference of `e^(i theta) (z - a) / (1 - conj(a) z)`; `square` returns
/// `|Phi'|^2`, a planted wrong formula.
fn numeric(h: usize, w: usize, square: bool) -> Vec<f64> {
    let (a, theta) = (Complex::new(0.3f64, -0.2), 0.7f64);
    let phi = |z: Complex<f64>| {
        Complex::from_polar(1.0, theta) * (z - a) / (Complex::new(1.0, 0.0) - a.conj() * z)
    };
    let axis = |n: usize| -> Vec<f64> {
        (0..n)
            .map(|i| (-1.0 + 2.0 * i as f64 / (n - 1) as f64) * std::f64::consts::FRAC_1_SQRT_2)
            .collect()
    };
    let (xs, ys) = (axis(w), axis(h));
    let eps = 1e-6;
    let mut out = Vec::new();
    for y in &ys {
        for x in &xs {
            let z = Complex::new(*x, *y);
            let d = (phi(z + eps) - phi(z - eps)) / (2.0 * eps);
            out.push(if square { d.norm_sqr() } else { d.norm() });
        }
    }
    out
}

/// The `(rows, cols)` grid read as `(cols, rows)`: the axes exchanged.
fn transposed(v: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    (0..cols)
        .flat_map(|i| (0..rows).map(move |j| v[j * cols + i]))
        .collect()
}

fn agrees(got: &[f64], want: &[f64]) -> bool {
    got.len() == want.len()
        && got
            .iter()
            .zip(want)
            .all(|(g, w)| (g - w).abs() <= 1e-5 * w.abs())
}

#[test]
fn radial_is_one_over_the_radius_on_odd_and_non_square_grids() {
    for shape in [[2, 3, 5, 7], [3, 1, 1, 6]] {
        let j = jac(&stage(ConformalMap::Radial { radius: 0.8 }, 1.0), &shape).unwrap();
        assert_eq!(j.len(), shape[0] * shape[2] * shape[3]);
        assert!(j.iter().all(|&v| v == 1.25));
    }
}

#[test]
fn mobius_matches_the_derivative_magnitude_of_the_python_map() {
    let j = jac(&stage(mobius(), 0.01), &[2, 1, 5, 7]).unwrap();
    let plane = &j[..35];
    assert!(agrees(plane, &numeric(5, 7, false)));
    assert_eq!(plane, &j[35..], "every batch item carries the same plane");
}

#[test]
fn planted_squared_and_swapped_formulas_are_rejected() {
    let j = jac(&stage(mobius(), 0.01), &[1, 1, 5, 7]).unwrap();
    assert!(!agrees(&j, &numeric(5, 7, true)), "|Phi'|^2 must fail");
    assert!(
        !agrees(&j, &transposed(&numeric(7, 5, false), 7, 5)),
        "swapped axes must fail"
    );
}

#[test]
fn f64_and_complex_references_give_their_real_dtype() {
    let k = stage(ConformalMap::Radial { radius: 0.3 }, 1.0);
    let mut s = Subject::fields(vec![(
        "image".into(),
        Entry::Array {
            data: Array::owned(&[1, 2, 3, 3], vec![Complex::new(0f64, 0.0); 18]).unwrap(),
            bool: false,
        },
    )]);
    k.apply(&mut s, &mut ctx(false, 1)).unwrap();
    let j = s
        .array("conformal_jacobian")
        .unwrap()
        .0
        .view::<f64>()
        .unwrap()
        .to_vec();
    assert_eq!(j, vec![1.0 / 0.3; 9]);
}

fn refused(k: &SfcKeys, s: &mut Subject<'static>, want: &str) {
    let e = k.apply(s, &mut ctx(false, 1)).unwrap_err();
    assert!(matches!(e, Error::Value(ref m) if m.contains(want)), "{e}");
    assert!(
        !s.contains("conformal_jacobian"),
        "nothing is written on a raise"
    );
}

#[test]
fn the_bound_and_finiteness_are_enforced_on_a_produced_map() {
    let shape = [1, 1, 4, 4];
    refused(
        &stage(ConformalMap::Radial { radius: 4.0 }, 1.0),
        &mut sample(&shape, vec![]),
        "minimum 0.25",
    );
    assert!(
        jac(&stage(ConformalMap::Radial { radius: 2.0 }, 1.0), &shape).is_ok(),
        "J = alpha / 2 passes"
    );
    refused(
        &stage(ConformalMap::Radial { radius: 1e-310 }, 1.0),
        &mut sample(&shape, vec![]),
        "not finite",
    );
}

#[test]
fn near_the_boundary_j_is_finite_and_the_corners_sit_on_the_unit_circle() {
    let near = ConformalMap::Mobius {
        re: 0.999,
        im: 0.0,
        theta: 0.0,
    };
    let j = jac(&stage(near, 1e-4), &[1, 1, 5, 7]).unwrap();
    assert!(j.iter().all(|v| v.is_finite()));
    for (f32_out, tol) in [(true, 1e-7), (false, 1e-15)] {
        let (x, y) = (disk_axis(7, f32_out), disk_axis(5, f32_out));
        for (a, b) in [(0, 0), (0, 4), (6, 0), (6, 4)] {
            assert!((x[a].hypot(y[b]) - 1.0).abs() < tol, "{f32_out} {a} {b}");
        }
    }
}

#[test]
fn no_map_no_reference_and_an_override_keep_their_behaviour() {
    let none = SfcKeys {
        conformal: None,
        ..stage(mobius(), 1.0)
    };
    refused(
        &none,
        &mut sample(&[1, 1, 2, 2], vec![]),
        "_conformal_jacobian_override",
    );
    let k = stage(mobius(), 1.0);
    refused(&k, &mut Subject::fields(vec![]), "needs a tensor");
    refused(&k, &mut sample(&[1, 4], vec![]), "(B, ..., H, W)");
    let over = Array::owned(&[1], vec![0f32]).unwrap();
    let mut s = sample(
        &[1, 1, 2, 2],
        vec![(
            "_conformal_jacobian_override",
            Entry::Array {
                data: over,
                bool: false,
            },
        )],
    );
    k.apply(&mut s, &mut ctx(false, 1)).unwrap();
    assert_eq!(
        s.array("conformal_jacobian")
            .unwrap()
            .0
            .view::<f32>()
            .unwrap(),
        [0.0]
    );
}

fn build(opts: &[(&str, Meta)]) -> Result<SfcKeys, String> {
    let given: Vec<(String, Meta)> = opts
        .iter()
        .map(|(k, v)| ((*k).to_owned(), v.clone()))
        .collect();
    let a = Args::new(&SfcKeys::SPEC, &given).map_err(|e| e.to_string())?;
    SfcKeys::build(&a).map_err(|e| e.to_string())
}

#[test]
fn options_build_and_every_bad_one_is_refused_by_name() {
    let on = ("conformal_jacobian", Meta::Bool(true));
    let map = |m: &str| ("conformal_map", Meta::Str(m.into()));
    let alpha = ("dc_alpha", Meta::Float(1.0));
    let k = build(&[on.clone(), map("radial"), alpha.clone()]).unwrap();
    assert_eq!(
        k.conformal.unwrap().map,
        ConformalMap::Radial { radius: 1.0 }
    );
    let m = build(&[
        on.clone(),
        map("mobius"),
        alpha.clone(),
        ("conformal_mobius_alpha_re", Meta::Float(0.5)),
    ])
    .unwrap();
    assert_eq!(
        m.conformal.unwrap().map,
        ConformalMap::Mobius {
            re: 0.5,
            im: 0.0,
            theta: 0.0
        }
    );
    let plain = build(std::slice::from_ref(&on)).unwrap();
    assert!(plain.conformal.is_none());
    let cases: [(Vec<(&str, Meta)>, &str); 10] = [
        (vec![on.clone(), map("spiral"), alpha.clone()], "spiral"),
        (vec![on.clone(), map("radial")], "dc_alpha"),
        (
            vec![on.clone(), map("radial"), ("dc_alpha", Meta::Int(0))],
            "dc_alpha",
        ),
        (vec![on.clone(), alpha.clone()], "needs conformal_map"),
        (
            vec![on.clone(), ("conformal_radius", Meta::Float(2.0))],
            "needs conformal_map",
        ),
        (
            vec![map("radial"), alpha.clone()],
            "conformal_jacobian: true",
        ),
        (
            vec![
                on.clone(),
                map("radial"),
                alpha.clone(),
                ("conformal_radius", Meta::Float(0.0)),
            ],
            "conformal_radius",
        ),
        (
            vec![
                on.clone(),
                map("radial"),
                alpha.clone(),
                ("conformal_mobius_theta", Meta::Float(0.1)),
            ],
            "conformal_mobius_theta",
        ),
        (
            vec![
                on.clone(),
                map("mobius"),
                alpha.clone(),
                ("conformal_radius", Meta::Float(2.0)),
            ],
            "conformal_radius",
        ),
        (
            vec![
                on,
                map("mobius"),
                alpha,
                ("conformal_mobius_alpha_re", Meta::Float(0.6)),
                ("conformal_mobius_alpha_im", Meta::Float(0.8)),
            ],
            "|alpha| < 1",
        ),
    ];
    for (opts, want) in cases {
        let e = build(&opts)
            .err()
            .unwrap_or_else(|| panic!("{opts:?} was accepted"));
        assert!(e.contains(want), "{want}: {e}");
    }
}
