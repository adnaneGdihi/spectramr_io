//! The clefts against what they are for: one width, one thickness of the grey matter, no cut at the date line, and
//! the waves of the CUDA kernel.

use super::super::shape::{Con, Scene, mask};
use super::WAVES;

const R: f64 = 70.0;
const T: f64 = 2.8;
const HALF: f64 = 0.8;
const DEPTH: f64 = 18.0;

/// Grey matter 1 and white matter 2 of a ball.
fn ball() -> Scene {
    let mut scene = Scene::default();
    for (tissue, d) in [(1, 0.0), (2, T)] {
        let cleft = Con::Cleft {
            c: [0.0; 3],
            a: [R - d; 3],
            waves: 17.0,
            phase: 1.3,
            half: HALF + d,
            depth: DEPTH,
        };
        scene.paint(tissue, mask(&[0, 1]), vec![cleft]);
    }
    scene
}

/// The tissues along a circle of radius `r` in the plane `z = 0`, a step every 0.05 mm.
fn ring(scene: &Scene, r: f64) -> Vec<u8> {
    let n = (std::f64::consts::TAU * r / 0.05) as usize;
    let at = |i: usize| 0.05 / r * i as f64;
    (0..n)
        .map(|i| scene.eval([r * at(i).cos(), r * at(i).sin(), 0.0]).0)
        .collect()
}

#[test]
fn a_cleft_has_one_width_and_grey_matter_one_thickness() {
    let line = ring(&ball(), R - 6.0);
    let runs = |of: u8| {
        let mut out: Vec<f64> = line
            .chunk_by(|a, b| a == b)
            .filter(|c| c[0] == of)
            .map(|c| 0.05 * c.len() as f64)
            .collect();
        out.sort_by(f64::total_cmp);
        out
    };
    let (water, grey) = (runs(0), runs(1));
    assert!(water.len() > 15, "{} clefts", water.len());
    // A circle cuts most of them at an angle, so the thinnest runs have the true width.
    let low = |v: &[f64]| v[v.len() / 8];
    assert!((low(&water) / (2.0 * HALF) - 1.0).abs() < 0.25, "{water:?}");
    assert!((low(&grey) / T - 1.0).abs() < 0.25, "{grey:?}");
}

#[test]
fn clefts_end_at_their_depth() {
    let scene = ball();
    assert!(ring(&scene, R - DEPTH - T - 0.5).iter().all(|&t| t == 2));
    assert!(ring(&scene, R + 0.1).iter().all(|&t| t == 0));
}

#[test]
fn the_kernel_has_the_same_waves() {
    let source = include_str!("../backend/cuda/patient/patient.cu");
    for w in &WAVES {
        let line = format!("{{{}, {}, {}, {:?}}}", w[0], w[1], w[2], w[3]);
        assert!(source.contains(&line), "{line}");
    }
}
