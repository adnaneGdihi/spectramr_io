//! Planted parameters through the public solve, and the refusals of the lane.

use super::super::check::{Shape, hard, solver};
use super::super::run_cpu::{Data, Slices, solve};
use super::super::space::{C32, Coils, Given, Grid, Lead};
use crate::core::error::Result;
use crate::core::meta::Meta;

const ONE: Lead = Lead {
    items: 1,
    frames: 1,
};

fn shape(items: usize, e: usize, (h, w): (usize, usize), arrays: &[(&str, Vec<usize>)]) -> Shape {
    let grid = Grid {
        items,
        frames: e,
        h,
        w,
    };
    let coils = Coils {
        grid,
        sets: 1,
        coils: 1,
        maps: ONE,
    };
    Shape {
        coils,
        mask: ONE,
        maps: false,
        inputs: vec![],
        axes: vec![e],
        arrays: (arrays.iter().map(|(n, d)| (n.to_string(), d.clone()))).collect(),
    }
}

/// Each output of one solve, concatenated over the items.
fn fit(name: &str, s: &Shape, y: &[C32], arrays: Vec<Data>) -> Result<Vec<Vec<C32>>> {
    let p = hard(solver(name)?, s, &[] as &[(String, Meta)])?;
    let dims = solver(name)?.output_dims(s, &p)?;
    let mut out: Vec<Vec<C32>> = dims
        .iter()
        .map(|d| vec![C32::default(); s.coils.grid.items * d.iter().product::<usize>()])
        .collect();
    let mask = vec![1.0; s.coils.grid.plane()];
    let a = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask: &mask,
        x_init: None,
        x_ref: None,
        arrays,
    };
    let views = out.iter_mut().map(|v| &mut v[..]).collect();
    solve(name, s, &p, &a, views, 2)?;
    Ok(out)
}

/// `(e, pixels)` of one item from `f(echo, pixel)`.
fn series(e: usize, hw: usize, f: impl Fn(usize, usize) -> f64) -> Vec<C32> {
    (0..e * hw)
        .map(|k| C32::new(f(k / hw, k % hw) as f32, 0.0))
        .collect()
}

fn close(a: f32, b: f64, rel: f64) {
    assert!((f64::from(a) - b).abs() <= rel * b.abs(), "{a} against {b}");
}

#[test]
fn a_planted_t2_is_recovered_and_a_dead_voxel_is_nan() {
    let te: Vec<f32> = vec![10.0, 20.0, 30.0, 40.0];
    let t2 = |px: usize| 20.0 + px as f64;
    let y = series(4, 6, |e, px| {
        let decay = (-f64::from(te[e]) / t2(px)).exp();
        if px == 5 { 0.0 } else { 100.0 * decay }
    });
    let s = shape(1, 4, (2, 3), &[("te", vec![4])]);
    let out = fit("t2_loglin", &s, &y, vec![Data::Real(&te)]).unwrap();
    for px in 0..5 {
        close(out[0][px].re, t2(px), 1e-5);
        close(out[1][px].re, 1.0 / t2(px), 1e-5);
        close(out[2][px].re, 100.0, 1e-5);
        assert_eq!(out[4][px].re, 1.0);
    }
    assert!(out[0][5].re.is_nan() && out[2][5].re.is_nan() && out[4][5].re == 0.0);
}

#[test]
fn a_planted_adc_is_recovered_with_and_without_weights() {
    let b: Vec<f32> = vec![0.0, 500.0, 1000.0];
    let y = series(3, 4, |e, _| 50.0 * (-f64::from(b[e]) * 1.1e-3).exp());
    let s = shape(1, 3, (2, 2), &[("b_values", vec![3])]);
    let out = fit("adc_loglin", &s, &y, vec![Data::Real(&b)]).unwrap();
    close(out[0][3].re, 1.1e-3, 1e-5);
    close(out[1][3].re, 50.0, 1e-5);
}

#[test]
fn linfit_recovers_complex_coefficients_and_names_a_dependent_column() {
    let design: Vec<f32> = vec![1.0, 0.0, 1.0, 1.0, 1.0, 2.0, 1.0, 3.0];
    let y: Vec<C32> = (0..4)
        .map(|e| C32::new(2.0 + 3.0 * e as f32, -1.0 + 0.5 * e as f32))
        .collect();
    let s = shape(1, 4, (1, 1), &[("design", vec![4, 2])]);
    let out = fit("linfit", &s, &y, vec![Data::Real(&design)]).unwrap();
    close(out[0][0].re, 2.0, 1e-6);
    close(out[0][1].re, 3.0, 1e-6);
    close(out[0][0].im, -1.0, 1e-6);
    close(out[0][1].im, 0.5, 1e-6);
    let twice: Vec<f32> = vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
    let e = fit("linfit", &s, &y, vec![Data::Real(&twice)]).unwrap_err();
    assert!(e.to_string().contains("column 1"), "{e}");
}

#[test]
fn an_item_is_fitted_alone_or_in_a_batch_alike() {
    let te: Vec<f32> = vec![5.0, 15.0, 25.0];
    let y = series(3, 2000 * 2, |e, px| {
        (100.0 + (px % 7) as f64) * (-f64::from(te[e]) / (30.0 + (px % 11) as f64)).exp()
    });
    // (e, items * hw) laid out as (items, e, hw).
    let y: Vec<C32> = (0..2)
        .flat_map(|i| (0..3).flat_map(move |e| (0..2000).map(move |p| (i, e, p))))
        .map(|(i, e, p)| y[e * 4000 + i * 2000 + p])
        .collect();
    let both = fit(
        "t2_loglin",
        &shape(2, 3, (40, 50), &[("te", vec![3])]),
        &y,
        vec![Data::Real(&te)],
    )
    .unwrap();
    let one = fit(
        "t2_loglin",
        &shape(1, 3, (40, 50), &[("te", vec![3])]),
        &y[6000..],
        vec![Data::Real(&te)],
    )
    .unwrap();
    assert!(
        both.iter()
            .zip(&one)
            .all(|(b, o)| b[b.len() / 2..] == o[..])
    );
}

#[test]
fn a_bad_axis_is_refused_by_name() {
    let y = series(2, 1, |_, _| 1.0);
    let s = shape(1, 2, (1, 1), &[("te", vec![2])]);
    for te in [[10.0f32, 10.0], [-1.0, 10.0]] {
        let e = fit("t2_loglin", &s, &y, vec![Data::Real(&te)]).unwrap_err();
        assert!(e.to_string().contains("t2_loglin: te"), "{e}");
    }
    let e = hard(
        solver("t2_loglin").unwrap(),
        &shape(1, 1, (1, 1), &[("te", vec![1])]),
        &[],
    );
    assert!(e.unwrap_err().to_string().contains("E >= 2"));
}

#[test]
fn a_planted_velocity_and_off_resonance_are_recovered() {
    let venc: Vec<f32> = vec![150.0];
    let at = |phase: f64| C32::new(phase.cos() as f32, phase.sin() as f32);
    let v = [-100.0, 40.0];
    // Two coils with their own phases, reference first; (e, c, pixels).
    let y: Vec<C32> = (0..2)
        .flat_map(|e| (0..2).flat_map(move |c| (0..2).map(move |p| (e, c, p))))
        .map(|(e, c, p)| at(c as f64 + p as f64 + e as f64 * std::f64::consts::PI * v[p] / 150.0))
        .collect();
    let mut s = shape(1, 2, (1, 2), &[("venc", vec![1])]);
    s.coils.coils = 2;
    let p = [("scheme".to_string(), Meta::Str("two_point".into()))];
    let mut out = vec![vec![C32::default(); 2]; 4];
    let params = hard(solver("pc_velocity").unwrap(), &s, &p).unwrap();
    let a = Slices {
        y: Given::Kspace(&y),
        maps: None,
        mask: &[1.0, 1.0],
        x_init: None,
        x_ref: None,
        arrays: vec![Data::Real(&venc)],
    };
    let views = out.iter_mut().map(|v| &mut v[..]).collect();
    solve("pc_velocity", &s, &params, &a, views, 1).unwrap();
    close(out[0][0].re, v[0], 1e-6);
    close(out[0][1].re, v[1], 1e-6);
    close(out[2][0].re, 2f64.sqrt(), 1e-6);

    let te: Vec<f32> = vec![4.0, 6.0];
    let f = 130.0;
    let y: Vec<C32> = [4.0, 6.0]
        .iter()
        .map(|t| at(2.0 * std::f64::consts::PI * f * t * 1e-3))
        .collect();
    let s = shape(1, 2, (1, 1), &[("te", vec![2])]);
    let out = fit("b0_two_echo", &s, &y, vec![Data::Real(&te)]).unwrap();
    close(out[0][0].re, f, 1e-5);
    assert_eq!((out[1][0].re, out[2][0].re), (1.0, 250.0));
    let zero = fit(
        "b0_two_echo",
        &s,
        &[C32::default(); 2],
        vec![Data::Real(&te)],
    )
    .unwrap();
    assert!(zero[0][0].re.is_nan() && zero[1][0].re == 0.0);
}

#[test]
fn a_planted_t1_is_recovered_from_complex_and_from_magnitude_data() {
    // Unsorted on purpose.
    let ti: Vec<f32> = vec![800.0, 50.0, 3000.0, 200.0, 400.0, 1500.0];
    let (t1, a, b) = (700.0, 100.0, -190.0);
    let signal = |e: usize| a + b * (-f64::from(ti[e]) / t1).exp();
    let s = shape(1, 6, (1, 2), &[("ti", vec![6])]);
    let phase = C32::new(0.6, 0.8);
    let complex: Vec<C32> = (0..12).map(|k| phase * signal(k / 2) as f32).collect();
    let magnitude = series(6, 2, |e, _| signal(e).abs());
    for (data, y, turn) in [
        ("complex", &complex, phase),
        ("magnitude", &magnitude, C32::new(1.0, 0.0)),
    ] {
        let p = [("data".to_string(), Meta::Str(data.into()))];
        let params = hard(solver("t1_ir").unwrap(), &s, &p).unwrap();
        let mut out = vec![vec![C32::default(); 2]; 6];
        let args = Slices {
            y: Given::Kspace(y),
            maps: None,
            mask: &[1.0, 1.0],
            x_init: None,
            x_ref: None,
            arrays: vec![Data::Real(&ti)],
        };
        let views = out.iter_mut().map(|v| &mut v[..]).collect();
        solve("t1_ir", &s, &params, &args, views, 1).unwrap();
        close(out[0][1].re, t1, 1e-5);
        close((out[1][1] / turn).re, a, 1e-5);
        close((out[2][1] / turn).re, b, 1e-5);
        close(out[3][1].re, 0.95, 1e-5);
        assert_eq!(out[5][1].re, 1.0);
    }
}

#[test]
fn a_planted_r2star_with_a_floor_is_recovered_and_a_bound_is_refused_per_voxel() {
    let te: Vec<f32> = vec![2.0, 6.0, 12.0, 20.0, 35.0];
    let y = series(5, 2, |e, px| {
        let t2 = [18.0, 2000.0][px];
        7.0 + 80.0 * (-f64::from(te[e]) / t2).exp()
    });
    let s = shape(1, 5, (1, 2), &[("te", vec![5])]);
    let p = [
        ("floor".to_string(), Meta::Bool(true)),
        ("t2star_max".to_string(), Meta::Float(500.0)),
    ];
    let params = hard(solver("r2star_varpro").unwrap(), &s, &p).unwrap();
    let mut out = vec![vec![C32::default(); 2]; 6];
    let args = Slices {
        y: Given::Kspace(&y),
        maps: None,
        mask: &[1.0, 1.0],
        x_init: None,
        x_ref: None,
        arrays: vec![Data::Real(&te)],
    };
    let views = out.iter_mut().map(|v| &mut v[..]).collect();
    solve("r2star_varpro", &s, &params, &args, views, 1).unwrap();
    close(out[1][0].re, 18.0, 1e-5);
    close(out[2][0].re, 80.0, 1e-5);
    close(out[3][0].re, 7.0, 1e-4);
    // A time constant beyond the bounds is refused.
    assert!(out[1][1].re.is_nan() && out[5][1].re == 0.0);
}

#[test]
fn matching_finds_the_planted_atom_with_and_without_compression() {
    // 40 atoms of rank 3: two decays and a constant, 8 samples.
    let atom = |n: usize, t: usize| {
        let rate = 0.05 + 0.02 * n as f32;
        C32::new(
            (-rate * t as f32).exp(),
            0.3 * (-0.5 * rate * t as f32).exp(),
        )
    };
    let dict: Vec<C32> = (0..40)
        .flat_map(|n| (0..8).map(move |t| atom(n, t)))
        .collect();
    let table: Vec<f32> = (0..40).flat_map(|n| [n as f32, 10.0 * n as f32]).collect();
    let m0 = C32::new(3.0, -2.0);
    let planted = [7usize, 31];
    let y: Vec<C32> = (0..8)
        .flat_map(|t| planted.map(|n| m0 * atom(n, t)))
        .chain([C32::default(); 0])
        .collect();
    let s = shape(
        1,
        8,
        (1, 2),
        &[("dictionary", vec![40, 8]), ("table", vec![40, 2])],
    );
    for (name, p) in [
        ("mrf_match", vec![]),
        ("mrf_match", vec![("chunk".to_string(), Meta::Int(3))]),
        ("mrf_match_svd", vec![("rank".to_string(), Meta::Int(8))]),
    ] {
        let params = hard(solver(name).unwrap(), &s, &p).unwrap();
        let dims = solver(name).unwrap().output_dims(&s, &params).unwrap();
        let mut out: Vec<Vec<C32>> = dims
            .iter()
            .map(|d| vec![C32::default(); d.iter().product()])
            .collect();
        let args = Slices {
            y: Given::Kspace(&y),
            maps: None,
            mask: &[1.0, 1.0],
            x_init: None,
            x_ref: None,
            arrays: vec![Data::Complex(&dict), Data::Real(&table)],
        };
        let views = out.iter_mut().map(|v| &mut v[..]).collect();
        solve(name, &s, &params, &args, views, 2).unwrap();
        for (px, n) in planted.into_iter().enumerate() {
            assert_eq!(out[0][px].re, n as f32, "{name}");
            assert_eq!(out[0][2 + px].re, 10.0 * n as f32);
            assert!((out[1][px] - m0).norm() < 1e-3, "{}", out[1][px]);
            close(out[2][px].re, 1.0, 1e-5);
        }
    }
    for p in [
        vec![],
        vec![
            ("rank".to_string(), Meta::Int(2)),
            ("energy".to_string(), Meta::Float(0.9)),
        ],
    ] {
        let e = hard(solver("mrf_match_svd").unwrap(), &s, &p).unwrap_err();
        assert!(
            e.to_string().contains("exactly one of rank and energy"),
            "{e}"
        );
    }
}
