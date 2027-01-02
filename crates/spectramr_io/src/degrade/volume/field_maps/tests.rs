//! The per-axis tables of the smooth fields against their definitions, and the axes' invariants.

use super::super::geometry::{Fields, Geometry};
use super::super::{Data, DataMut, VolumeCall, apply_volume};
use super::grids::{Poly, Upsampled, Waves};
use crate::core::meta::Meta;
use crate::degrade::C32;
use crate::degrade::grid::field_axes_3d;
use crate::degrade::{Draws, Inputs};

const DIMS: [usize; 3] = [5, 6, 7];
const SHAPE: [usize; 5] = [2, 2, 5, 6, 7];

fn geometry(mode: &str) -> Geometry {
    Geometry::from_fields(&Fields {
        mode: Some(mode.into()),
        voxel_mm: Some(vec![2.0, 1.0, 1.0]),
        ..Fields::default()
    })
    .unwrap()
}

fn run(name: &str, mode: &str, threads: usize, opts: &[(String, Meta)]) -> (Vec<C32>, Vec<C32>) {
    let x: Vec<C32> = (0..SHAPE.iter().product::<usize>())
        .map(|i| C32::new(1.0 + (i % 7) as f32, (i % 5) as f32 - 2.0))
        .collect();
    let mut y = vec![C32::default(); x.len()];
    let geometry = geometry(mode);
    let call = VolumeCall {
        name,
        shape: SHAPE,
        theta: 1.0,
        master_seed: Some(5),
        threads,
        geometry: &geometry,
    };
    apply_volume(
        &call,
        Data::Complex(&x),
        DataMut::Complex(&mut y),
        opts,
        &Draws::default(),
        &Inputs::default(),
    )
    .unwrap();
    (x, y)
}

#[test]
fn a_polynomials_mean_is_the_mean_of_its_rows() {
    let p = Poly {
        axes: field_axes_3d(DIMS, Some([2.0, 1.0, 1.5])).0,
        terms: vec![([0, 0, 1], 0.1), ([2, 0, 0], 1.0), ([1, 1, 1], 0.3)],
        comps: 1,
        coef: vec![0.5, -1.25, 2.0, 1.0, 0.0, 0.5],
    };
    let (xp, [d, h, w]) = (p.x_powers(), DIMS);
    for (s, mean) in p.means().into_iter().enumerate() {
        let (mut sum, mut row) = (0f64, vec![0f32; w]);
        for line in 0..d * h {
            p.row(&xp, (s, 0), (line / h, line % h), &mut row);
            sum += row.iter().map(|&v| f64::from(v)).sum::<f64>();
        }
        assert!((sum / (d * h * w) as f64 - f64::from(mean)).abs() < 1e-6);
    }
}

#[test]
fn the_wave_tables_hold_each_angle_sum_and_difference() {
    let axes = field_axes_3d(DIMS, None).0;
    let (f, pi) = ([1.5f32, -0.7, 2.2, 0.9], f64::from(std::f32::consts::PI));
    let waves = Waves::new(&axes, &[f], 1);
    for at in [(0, 0), (4, 5), (2, 3)] {
        let (sum, diff, x) = waves.rows(0, at).next().unwrap();
        let angle = |a: usize, i: usize| pi * f64::from(f[a]) * f64::from(axes[a][i]);
        let (z, y) = (angle(0, at.0), angle(1, at.1));
        assert!((sum[0] - (z + y).sin()).abs() < 1e-12 && (sum[1] - (z + y).cos()).abs() < 1e-12);
        assert!((diff[0] - (z - y).sin()).abs() < 1e-12 && (diff[1] - (z - y).cos()).abs() < 1e-12);
        let last = angle(2, 6) + f64::from(f[3]);
        assert!((x[6][0] - last.sin()).abs() < 1e-12);
    }
}

#[test]
fn upsampling_keeps_the_corner_nodes() {
    let noise: Vec<f32> = (0..8).map(|i| (i * i) as f32).collect();
    let up = Upsampled::new(&noise, [2, 2, 2], DIMS);
    let mut row = vec![0f32; 7];
    up.row(0, (4, 5), &mut row);
    assert_eq!((row[0], row[3], row[6]), (36.0, 42.5, 49.0));
}

#[test]
fn every_field_axis_ignores_the_thread_count_and_the_phase_axes_lose_no_phase_only_signal() {
    for name in [
        "b0",
        "b0_geometric_distortion",
        "bias",
        "susceptibility",
        "coil_miscal",
        "geometric_warp",
        "gradient_nonlinearity",
        "magic_angle",
        "concomitant_phase",
    ] {
        for mode in ["multislice_2d", "volume_3d"] {
            let (x, one) = run(name, mode, 1, &[]);
            assert_eq!(one, run(name, mode, 4, &[]).1, "{name} {mode}");
            assert_ne!(one, x, "{name} {mode}");
        }
    }
    let (x, y) = run("concomitant_phase", "volume_3d", 1, &[]);
    assert!(
        x.iter()
            .zip(&y)
            .all(|(a, b)| (a.norm() - b.norm()).abs() < 1e-5)
    );
    let none = [("max_dropout_pct".to_owned(), Meta::Float(0.0))];
    let (x, y) = run("susceptibility", "volume_3d", 1, &none);
    assert!(
        x.iter()
            .zip(&y)
            .all(|(a, b)| (a.norm() - b.norm()).abs() < 1e-5)
    );
}
