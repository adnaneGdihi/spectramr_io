//! `ideal_smooth` on voxels whose answer is written down, and its parabolas against differences of
//! the objective they lie on.

use super::smooth::{Echoes, Part, Smooth};
use super::tests_maps::{maps, near};
use crate::solvers::space::{C32, Space};
use crate::solvers::space_cpu::CpuSpace;
use std::f64::consts::TAU;

const TE: [f32; 4] = [1.2, 2.3, 3.1, 4.4];
const FAT: [f32; 1] = [-400.0];
const ARRAYS: [(&str, &[f32]); 3] = [
    ("te", &TE),
    ("fat_frequency", &FAT),
    ("fat_amplitude", &[1.0]),
];

/// The echoes of voxels with water `3` and fat `1`, the other way where `fatty`, at `field` Hz.
fn echoes(n: usize, field: impl Fn(usize) -> f64, fatty: impl Fn(usize) -> bool) -> Vec<C32> {
    let of = |t: f64, v: usize| {
        let (water, fat) = if fatty(v) { (1.0, 3.0) } else { (3.0, 1.0) };
        let (sin, cos) = (TAU * f64::from(FAT[0]) * t).sin_cos();
        let z = num_complex::Complex64::new(water + fat * cos, fat * sin)
            * num_complex::Complex64::from_polar(1.0, 0.4 + TAU * field(v) * t);
        C32::new(z.re as f32, z.im as f32)
    };
    (TE.iter())
        .flat_map(|t| {
            (0..n)
                .map(|v| of(f64::from(*t) * 1e-3, v))
                .collect::<Vec<_>>()
        })
        .collect()
}

#[test]
fn blocks_of_water_and_fat_keep_apart_on_a_ramp() {
    let (h, w) = (20, 64);
    let field = |v: usize| -60.0 + 4.0 * (v % w) as f64;
    let fatty = |v: usize| (v / w / 5 + v % w / 7).is_multiple_of(3);
    let y = echoes(h * w, field, fatty);
    let opts = [("noise_sigma", 1e-3), ("lam", 1e-3)];
    let shape = [1, 4, 1, h, w];
    let (out, share) = maps("ideal_smooth", shape, &y, &ARRAYS, &opts, 3).unwrap();
    for v in 0..h * w {
        let (water, fat) = if fatty(v) { (1.0, 3.0) } else { (3.0, 1.0) };
        near(out[0][v].norm(), water, 2e-2, "water");
        near(out[1][v].norm(), fat, 2e-2, "fat");
        near(out[3][v].re, field(v), 1.0, "b0");
    }
    assert_eq!(share, [1.0]);
    let (alone, _) = maps("ideal_smooth", shape, &y, &ARRAYS, &opts, 1).unwrap();
    assert_eq!(out, alone);
}

/// `rhs / S` is less the gradient of the summed values, and `S^2 (K + lam L)` has a unit diagonal.
#[test]
fn the_parabolas_touch_the_objective() {
    let job = Echoes {
        e: 3,
        h: 3,
        w: 4,
        power_min: 0.0,
    };
    let (n, lam) = (12, 0.7);
    let mut table = vec![0.0; job.table_len()];
    table[..7].copy_from_slice(&[3.0, 0.8, 1.0, 1.7, 0.2215, 2.6, 0.0947]);
    let s = CpuSpace::new(1, 1);
    let draw = crate::solvers::tests::draw(5, 4 * n);
    let own = crate::solvers::space_cpu::CpuVector::Own;
    let g = own(draw[..3 * n].to_vec());
    // Voxel 5 lies outside the region.
    let point: Vec<C32> = (0..n)
        .map(|v| {
            C32::new(
                if v == 5 { 0.0 } else { draw[3 * n + v].re },
                f32::from(u8::from(v != 5)),
            )
        })
        .collect();
    let run = |part, point: &[C32]| {
        let (mut curve, mut rhs) = (s.vector(n).unwrap(), s.vector(n).unwrap());
        let data = (&g, &own(point.to_vec()));
        s.surrogate(part, &job, &table, lam, data, (&mut curve, &mut rhs))
            .unwrap();
        (curve, rhs)
    };
    let total = |point: &[C32]| -> f64 {
        (run(Part::Value, point).1.get().iter())
            .map(|v| f64::from(v.re))
            .sum()
    };
    let (curve, rhs) = run(Part::Step, &point);
    for v in 0..n {
        let (scale, got) = (f64::from(curve.get()[v].im), f64::from(rhs.get()[v].re));
        if v == 5 {
            assert_eq!((scale, got), (0.0, 0.0));
            continue;
        }
        let shift = |by: f32| {
            let mut p = point.clone();
            p[v].re += by;
            total(&p)
        };
        let slope = (shift(1e-2) - shift(-1e-2)) / 2e-2;
        assert!(
            (got / scale + slope).abs() < 2e-3 * (1.0 + slope.abs()),
            "voxel {v}"
        );
        let mut unit = vec![C32::default(); n];
        unit[v].re = 1.0;
        let mut out = s.vector(n).unwrap();
        s.curvature(&job, lam, &curve, &own(unit), &mut out)
            .unwrap();
        assert!((out.get()[v].re - 1.0).abs() < 1e-5, "voxel {v}");
    }
}
