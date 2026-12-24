//! `bssfp_planet` and `bssfp_oracle` on signals whose parameters are written down.

use super::tests_maps::{maps, near};
use crate::solvers::space::C32;
use num_complex::Complex64;

/// T1, T2 (ms) and off-resonance (Hz) of the voxels.
const TISSUE: [[f64; 3]; 4] = [
    [830.0, 80.0, 0.0],
    [1400.0, 100.0, 40.0],
    [300.0, 60.0, -55.0],
    [500.0, 30.0, 12.5],
];
const TR: f64 = 8.0;
const ANGLE: f64 = 30.0;

/// The steady state right after the pulse by running the sequence: rotation about x, relaxation
/// and precession for TR, in the frame that follows the RF phase.
fn after_pulse([t1, t2, f]: [f64; 3], increment: f64) -> Complex64 {
    let (sin, cos) = ANGLE.to_radians().sin_cos();
    let (e1, e2) = ((-TR / t1).exp(), (-TR / t2).exp());
    let turn = std::f64::consts::TAU * f * TR * 1e-3 - increment;
    let (st, ct) = turn.sin_cos();
    let mut m = [0.0, 0.0, 1.0];
    for _ in 0..(40.0 * t1 / TR) as usize {
        m = [m[0], cos * m[1] + sin * m[2], cos * m[2] - sin * m[1]];
        let (x, y) = (m[0], m[1]);
        m = [
            e2 * (ct * x - st * y),
            e2 * (st * x + ct * y),
            1.0 + e1 * (m[2] - 1.0),
        ];
    }
    Complex64::new(m[0], cos * m[1] + sin * m[2])
}

/// `(N, 1, voxels)` at the echo, M0 = 1000, with a receive phase.
fn series(degrees: &[f32], te: f64) -> Vec<C32> {
    let mut y = Vec::new();
    for p in degrees {
        for t in TISSUE {
            let echo = Complex64::from_polar(
                1000.0 * (-te / t[1]).exp(),
                0.9 + std::f64::consts::TAU * t[2] * te * 1e-3,
            );
            let s = after_pulse(t, f64::from(*p).to_radians()) * echo;
            y.push(C32::new(s.re as f32, s.im as f32));
        }
    }
    y
}

fn recovered(name: &str, degrees: &[f32], tol: f64) {
    let y = series(degrees, 4.0);
    let opts = [
        ("tr", TR),
        ("flip_angle", ANGLE),
        ("te", 4.0),
        ("noise_sigma", 1e-3),
    ];
    let arrays = [("phase_cycle", degrees)];
    let shape = [1, degrees.len(), 1, 1, TISSUE.len()];
    let (out, share) = maps(name, shape, &y, &arrays, &opts, 1).unwrap();
    assert_eq!(share, [1.0], "{name}");
    for (v, [t1, t2, f]) in TISSUE.into_iter().enumerate() {
        near(out[0][v].re, t1, tol * t1, "T1");
        near(out[1][v].re, t2, tol * t2, "T2");
        near(out[2][v].re, 1000.0, tol * 1000.0, "M0");
        near(out[3][v].re, f, 0.02, "b0");
    }
    near(out[8][0].re, 62.5, 1e-5, "alias limit");
}

fn even(n: usize, from: f32) -> Vec<f32> {
    (0..n).map(|k| from + 360.0 * k as f32 / n as f32).collect()
}

#[test]
fn both_return_the_tissue_of_a_simulated_sequence() {
    for name in ["bssfp_planet", "bssfp_oracle"] {
        for degrees in [even(6, 0.0), even(12, 15.0), even(9, -180.0)] {
            recovered(name, &degrees, 2e-3);
        }
    }
    recovered("bssfp_oracle", &even(4, 45.0), 2e-3);
    recovered(
        "bssfp_planet",
        &[0.0, 50.0, 110.0, 160.0, 200.0, 280.0, 330.0],
        2e-3,
    );
}

#[test]
fn both_refuse_phase_cycles_they_cannot_read() {
    let call = |name: &str, degrees: &[f32]| {
        let y = series(degrees, 4.0);
        let opts = [("tr", TR), ("flip_angle", ANGLE), ("noise_sigma", 1.0)];
        let shape = [1, degrees.len(), 1, 1, TISSUE.len()];
        maps(name, shape, &y, &[("phase_cycle", degrees)], &opts, 1)
    };
    assert!(call("bssfp_planet", &even(5, 0.0)).is_err());
    // 360 is 0 again, so 5 are left.
    let twice = [0.0, 60.0, 120.0, 180.0, 240.0, 360.0];
    assert!(call("bssfp_planet", &twice).is_err());
    assert!(call("bssfp_oracle", &even(3, 0.0)).is_err());
    assert!(call("bssfp_oracle", &twice).is_err());
    assert!(call("bssfp_oracle", &[0.0, 90.0, 180.0, 300.0]).is_err());
}
