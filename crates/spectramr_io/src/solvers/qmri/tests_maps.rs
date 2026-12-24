//! The maps from few images on voxels whose answer is written down, through the public solve.

use super::super::check::{Shape, hard, solver};
use super::super::methods::{STATS, Stat};
use super::super::run_cpu::{Data, Slices, solve};
use super::super::space::{C32, Coils, Given, Grid, Lead};
use crate::core::error::Result;
use crate::core::meta::Meta;
use std::f64::consts::TAU;

type Opts<'a> = [(&'a str, f64)];

/// The outputs and the `valid_share` of `(items, frames, coils, h, w)` images.
pub(super) fn maps(
    name: &str,
    [items, frames, coils, h, w]: [usize; 5],
    y: &[C32],
    arrays: &[(&str, &[f32])],
    opts: &Opts,
    threads: usize,
) -> Result<(Vec<Vec<C32>>, Vec<f64>)> {
    let one = Lead {
        items: 1,
        frames: 1,
    };
    let shape = Shape {
        coils: Coils {
            grid: Grid {
                items,
                frames,
                h,
                w,
            },
            sets: 1,
            coils,
            maps: one,
        },
        axes: vec![frames],
        mask: one,
        maps: false,
        inputs: vec![],
        arrays: (arrays.iter())
            .map(|(k, v)| (k.to_string(), vec![v.len()]))
            .collect(),
    };
    let row = solver(name)?;
    let opts: Vec<(String, Meta)> = (opts.iter())
        .map(|(k, v)| {
            let whole = ["window", "smooth"].contains(k);
            let v = if whole {
                Meta::Int(*v as i64)
            } else {
                Meta::Float(*v)
            };
            (k.to_string(), v)
        })
        .collect();
    let p = hard(row, &shape, &opts)?;
    let mask = vec![1.0; h * w];
    let given = Slices {
        y: Given::Kspace(y),
        maps: None,
        mask: &mask,
        x_init: None,
        x_ref: None,
        arrays: arrays.iter().map(|(_, v)| Data::Real(v)).collect(),
    };
    let mut out: Vec<Vec<C32>> = (row.output_dims(&shape, &p)?.iter())
        .map(|d| vec![C32::default(); items * d.iter().product::<usize>()])
        .collect();
    let views = out.iter_mut().map(|v| &mut v[..]).collect();
    let record = solve(name, &shape, &p, &given, views, threads)?;
    let at = Stat::ValidShare as usize * (record.len() / STATS.len());
    Ok((out, record[at..at + items].to_vec()))
}

pub(super) fn near(got: f32, want: f64, tol: f64, what: &str) {
    let off = (f64::from(got) - want).abs();
    assert!(off <= tol, "{what}: {got} is not {want}");
}

/// One fat peak at -400 Hz: opposed at 1.25 ms, in phase at 2.5 ms.
const DIXON: [(&str, &[f32]); 3] = [
    ("te", &[1.25, 2.5]),
    ("fat_frequency", &[-400.0]),
    ("fat_amplitude", &[1.0]),
];

/// Both echoes of `(h, w)` voxels of water 3 and fat 1 at `field(voxel)` Hz.
fn echoes(n: usize, field: impl Fn(usize) -> f64) -> Vec<C32> {
    let echo = |t: f64, size: f64| {
        let turn = move |v: f64| 0.4 + TAU * v * t * 1e-3;
        let field = &field;
        (0..n).map(move |v| {
            let z = num_complex::Complex64::from_polar(size, turn(field(v)));
            C32::new(z.re as f32, z.im as f32)
        })
    };
    echo(1.25, 2.0).chain(echo(2.5, 4.0)).collect()
}

/// Water 3, fat 1: `|s| = 2` opposed and 4 in phase, which water 1 and fat 3 give as well.
#[test]
fn dixon_two_point_tells_three_parts_water_from_three_parts_fat() {
    let (h, w) = (12, 16);
    let field = |v: usize| 40.0 + 3.0 * (v % w) as f64;
    let y = echoes(h * w, field);
    let opts = [("noise_sigma", 1e-3), ("smooth", 0.0)];
    let (out, share) = maps("dixon_two_point", [1, 2, 1, h, w], &y, &DIXON, &opts, 3).unwrap();
    for v in 0..h * w {
        let (water, fat) = (out[0][v], out[1][v]);
        near(water.norm(), 3.0, 1e-5, "water");
        near(fat.norm(), 1.0, 1e-5, "fat");
        near(out[2][v].re, 0.25, 1e-6, "fat fraction");
        near(out[3][v].re, field(v), 1e-3, "b0");
        // Both keep the phase of the first echo.
        near(water.arg(), 0.4 + TAU * field(v) * 1.25e-3, 1e-5, "phase");
        assert_eq!(out[4][v].re, 1.0);
    }
    near(out[5][0].re, 400.0, 1e-3, "alias limit");
    assert_eq!(share, [1.0]);
    let (alone, _) = maps("dixon_two_point", [1, 2, 1, h, w], &y, &DIXON, &opts, 1).unwrap();
    assert_eq!(out, alone);
}

/// The field passes the 200 Hz at which the wrong candidate of a voxel alone is closer to 0.
#[test]
fn dixon_two_point_carries_the_choice_along_a_ramp() {
    let (h, w) = (9, 64);
    let field = |v: usize| 6.0 * (v % w) as f64;
    let y = echoes(h * w, field);
    let opts = [("noise_sigma", 1e-3), ("smooth", 0.0)];
    let call = |threads| {
        maps(
            "dixon_two_point",
            [1, 2, 1, h, w],
            &y,
            &DIXON,
            &opts,
            threads,
        )
    };
    let (out, share) = call(1).unwrap();
    for v in 0..h * w {
        near(out[2][v].re, 0.25, 1e-6, "fat fraction");
        near(out[3][v].re, field(v), 1e-3, "b0");
    }
    near(out[6][0].re, 200.0, 1e-3, "swap limit");
    assert_eq!((out, share), call(4).unwrap());
}

/// A voxel whose own field is far from its neighbours' is not theirs to settle.
#[test]
fn dixon_two_point_rejects_a_voxel_that_disagrees_and_silence() {
    let (h, w) = (16, 16);
    let mut y = echoes(h * w, |v| if v == 100 { 150.0 } else { 20.0 });
    y[40] = C32::default();
    y[h * w + 40] = C32::default();
    let opts = [("noise_sigma", 1e-3)];
    let (out, share) = maps("dixon_two_point", [1, 2, 1, h, w], &y, &DIXON, &opts, 1).unwrap();
    for v in 0..h * w {
        let bad = [40, 100].contains(&v);
        assert_eq!(out[4][v].re, f32::from(u8::from(!bad)), "voxel {v}");
        assert_eq!(out[2][v].re.is_nan(), bad, "voxel {v}");
    }
    assert!((share[0] - 254.0 / 256.0).abs() < 1e-12);
}

#[test]
fn dixon_two_point_refuses_echoes_that_do_not_separate() {
    let y = echoes(4, |_| 0.0);
    let opts = [("noise_sigma", 1.0)];
    let call = |te: &[f32]| {
        let arrays = [("te", te), DIXON[1], DIXON[2]];
        maps("dixon_two_point", [1, 2, 1, 2, 2], &y, &arrays, &opts, 1)
    };
    assert!(call(&[1.25, 2.5]).is_ok());
    for te in [[1.25, 3.75], [1.25, 1.25], [0.625, 1.875]] {
        assert!(call(&te).is_err(), "{te:?}");
    }
}

/// `k = 100 rad/G^2`: 0.1 G turns the images by +1 and -1 rad, so their phase is 2 rad.
#[test]
fn b1_bloch_siegert_reads_the_field_from_half_the_phase_between_the_images() {
    let turns = [1.0, 0.25, 1.75, -1.0];
    let (sizes, receive) = ([3.0f64, 5.0], [0.3, -2.0]);
    let mut y = vec![C32::default(); 2 * 2 * 4];
    for (k, z) in y.iter_mut().enumerate() {
        let (image, c, v) = (k / 8, k / 4 % 2, k % 4);
        let turn = if image == 0 { turns[v] } else { -turns[v] };
        let v = num_complex::Complex64::from_polar(sizes[c], receive[c] + turn);
        *z = C32::new(v.re as f32, v.im as f32);
    }
    let opts = [("k_bs", 100.0), ("b1_nominal", 0.05), ("noise_sigma", 1e-3)];
    let solve = |y: &[C32], opts: &Opts| maps("b1_bloch_siegert", [1, 2, 2, 1, 4], y, &[], opts, 1);
    let (out, _) = solve(&y, &opts).unwrap();
    near(out[0][0].re, 2.0, 1e-6, "b1");
    near(out[1][0].re, 0.1, 1e-7, "peak field");
    near(out[2][0].re, 2.0, 1e-6, "phase");
    near(
        out[1][1].re,
        0.05,
        1e-7,
        "a quarter of the phase is half the field",
    );
    // 3.5 rad reads as -2.78, and so does the wrong order of the images.
    let valid: Vec<f32> = out[3].iter().map(|v| v.re).collect();
    assert_eq!(valid, [1.0, 1.0, 0.0, 0.0]);
    assert!(out[0][2].re.is_nan() && out[1][3].re.is_nan());
    let wide = [&opts[..], &[("phase_max", 4.0)]].concat();
    let (out, _) = solve(&y, &wide).unwrap();
    near(out[2][2].re, 3.5, 1e-6, "phase past pi");
    assert!(solve(&y, &opts[1..]).is_err() && solve(&y, &opts[..1]).is_err());
}
