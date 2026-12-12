//! `RandomB0Distortion` units: the field is a displacement in voxels bounded by
//! `max_displacement`, and the pull-back `x -> x + d(x)` folds nowhere at the default (2.0).
//! The planted owner rule (`(b - mean) / std * 100 * strength`) must fail both checks.

use super::b0_distortion::{field, small};

/// Box-Muller normals from a fixed LCG, so the test needs no RNG crate.
fn normals(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let mut uni = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((s >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    };
    (0..n)
        .map(|_| {
            let (a, b) = (uni(), uni());
            ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
        })
        .collect()
}

/// The owner's rule as it was before the unit fix: a `std = 100` field used as voxels.
fn planted(noise: &[f32], u: f32, md: f64, [h, w]: [usize; 2]) -> Vec<f32> {
    let mut b = vec![0f32; h * w];
    let bc = super::super::super::kernels::interp::bicubic::bicubic;
    bc(noise, [1, small(h), small(w)], [h, w], &mut b, false, 1).unwrap();
    let n = b.len() as f64;
    let m = b.iter().map(|&v| f64::from(v)).sum::<f64>() / n;
    let sd = (b.iter().map(|&v| (f64::from(v) - m).powi(2)).sum::<f64>() / (n - 1.0)).sqrt();
    let k = (u * 2.0 - 1.0) * md as f32;
    b.iter()
        .map(|&v| (v - m as f32) / (sd as f32 + 1e-8) * 100.0 * k)
        .collect()
}

/// `None` when `|d| <= md` and `1 + dd/dx > 0` (central differences along W) everywhere, else
/// the first violation.
fn violation(d: &[f32], md: f64, [h, w]: [usize; 2]) -> Option<String> {
    let peak = d.iter().fold(0f32, |m, &v| m.max(v.abs()));
    if f64::from(peak) > md || !peak.is_finite() {
        return Some(format!("max |d| {peak} > {md}"));
    }
    for y in 0..h {
        for x in 1..w - 1 {
            let j = 1.0 + (d[y * w + x + 1] - d[y * w + x - 1]) / 2.0;
            if j <= 0.0 {
                return Some(format!("Jacobian {j} at ({y}, {x})"));
            }
        }
    }
    None
}

const SHAPES: [[usize; 2]; 4] = [[256, 256], [320, 288], [64, 17], [9, 9]];
const US: [f32; 4] = [0.0, 0.13, 0.62, 0.9999];

#[test]
fn field_is_bounded_and_fold_free_at_the_default() {
    for (i, &hw) in SHAPES.iter().enumerate() {
        for (k, &u) in US.iter().enumerate() {
            let noise = normals(small(hw[0]) * small(hw[1]), (i * 7 + k) as u64);
            let d = field(&noise, u, 2.0, hw, 2).unwrap();
            assert_eq!(violation(&d, 2.0, hw), None, "{hw:?} u={u}");
            let peak = d.iter().fold(0f32, |m, &v| m.max(v.abs()));
            let want = ((u * 2.0 - 1.0) * 2.0).abs();
            assert!(
                (peak - want).abs() <= want * 1e-6,
                "{hw:?} u={u}: {peak} vs {want}"
            );
        }
    }
}

#[test]
fn bound_holds_for_any_max_displacement() {
    for &md in &[0.05, 1.0, 4.0, 10.0] {
        let hw = [128, 96];
        let d = field(&normals(small(128) * small(96), 3), 0.999, md, hw, 1).unwrap();
        let peak = d.iter().fold(0f32, |m, &v| m.max(v.abs()));
        assert!(f64::from(peak) <= md, "md={md}: {peak}");
    }
}

#[test]
fn constant_field_is_zero_not_nan() {
    let d = field(&[1.5; 4], 0.9, 2.0, [8, 8], 1).unwrap();
    assert!(d.iter().all(|&v| v == 0.0));
}

#[test]
fn planted_owner_rule_is_rejected() {
    let hw = [256, 256];
    let noise = normals(small(256) * small(256), 11);
    let old = planted(&noise, 0.9, 2.0, hw);
    assert!(
        violation(&old, 2.0, hw).is_some(),
        "the old rule must fail the check"
    );
}
