//! Scalar references for the shared rules, the geometry on hand-checked planes, thread-count
//! independence of a batch, and non-finite parameters (an error or a mask, never a panic).

use super::super::rng::Stream;
use super::family::{Draws, Family};
use super::line_sets::LinePlan;
use super::rank::{Ladder, ensure_budget, first_drop};
use super::rules::{AcsRule, acs_lines, acs_window, center_patch, py_round};
use super::{batch_into, sle, traj};

#[test]
fn python_rounding_and_the_acs_rules() {
    assert_eq!((py_round(2.5), py_round(3.5), py_round(-0.5)), (2, 4, 0));
    assert_eq!(acs_lines(256, 0.08, AcsRule::TruncSymmetric), 118..138);
    assert_eq!(
        acs_lines(256, 0.08, AcsRule::RoundOnDc { min: 1 }),
        118..138
    );
    assert_eq!(acs_lines(255, 0.08, AcsRule::TruncEven), 117..137);
    assert_eq!(acs_lines(255, 0.08, AcsRule::TruncOnDc), 117..137);
    // An odd width: each owner places it differently (the open owner decision).
    assert_eq!(acs_lines(10, 0.3, AcsRule::RoundOnDc { min: 1 }), 4..7);
    assert_eq!(acs_lines(10, 0.3, AcsRule::RoundFromEdge { min: 1 }), 3..6);
    assert_eq!(acs_lines(10, 0.3, AcsRule::TruncSymmetric), 4..6);
    assert_eq!(acs_lines(10, 0.0, AcsRule::RoundOnDc { min: 0 }), 5..5);
    assert_eq!(acs_window(9, 10, 0.3), (3..6, 4..7));
}

#[test]
fn center_patch_counts_the_dc_bin_it_adds() {
    let mut m = vec![0u8; 16];
    // side round(4 * sqrt(0.01)) = 0 -> 1, box [1, 2) x [1, 2); DC (2, 2) lies outside it.
    assert_eq!(center_patch(&mut m, 4, 4, 0.01).unwrap(), 2);
    assert_eq!(
        (m[5], m[10], m.iter().map(|&v| v as usize).sum::<usize>()),
        (1, 1, 2)
    );
    let mut m = vec![0u8; 16];
    assert_eq!(center_patch(&mut m, 4, 4, f64::NAN).unwrap(), 1);
    assert_eq!(m[10], 1);
}

#[test]
fn budget_adds_and_drops_lines_by_priority_then_sets_dc() {
    let mut m = vec![0u8; 4 * 3];
    m[0..3].fill(1);
    ensure_budget(&mut m, 4, 3, 9, Some(true), &[3, 0, 2, 1]).unwrap();
    assert_eq!(m, [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 1, 1]);
    ensure_budget(&mut m, 4, 3, 3, Some(true), &[3, 0, 2, 1]).unwrap();
    assert_eq!(m, [0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1]);
}

#[test]
fn ladder_prefix_and_first_drop() {
    let (rows, cols) = (vec![0, 0, 1, 1, 0], vec![0, 1, 1, 0, 0]);
    let core = vec![0u8; 4];
    let l = Ladder::new(&rows, &cols, 2, 2, 2, &core).unwrap();
    assert_eq!(l.sample_count(0.5).unwrap(), 2);
    assert_eq!(l.sample_count(0.75).unwrap(), 4);
    let mut m = vec![0u8; 4];
    l.mask_into(2, &mut m).unwrap();
    assert_eq!(m, [1, 1, 0, 0]);
    let mut fd = vec![0i16; 2];
    first_drop(&[1, 1, 1, 0, 0, 0], 3, 1, 2, &mut fd).unwrap();
    assert_eq!(fd, [2, 1]);
}

fn families() -> Vec<Family> {
    vec![
        Family::RandomCartesian {
            core_fraction: 0.03,
            fraction: 0.25,
        },
        Family::Linear {
            core_fraction: 0.03,
            fraction: 0.25,
        },
        Family::Nested {
            core_fraction: 0.03,
            fraction: 0.2,
        },
        Family::UniformCartesian {
            rows: false,
            center_fraction: 0.08,
            fraction: 0.25,
        },
        Family::VdCartesian1d {
            rows: true,
            center_fraction: 0.08,
            current_center_fraction: 0.05,
            fraction: 0.2,
            density_power: 2.0,
        },
        Family::Vd2dGaussian {
            core_fraction: 0.03,
            fraction: 0.2,
            sigma_scaling: 0.25,
        },
        Family::VariableDensity {
            core_fraction: 0.03,
            fraction: 0.2,
            density_power: 2.0,
        },
        Family::DensityNested {
            line_rows: None,
            core_fraction: 0.03,
            fraction: 0.2,
            density_power: 2.0,
        },
        Family::DensityNested {
            line_rows: Some(false),
            core_fraction: 0.08,
            fraction: 0.3,
            density_power: 2.0,
        },
        Family::Cava {
            center_fraction: 0.03,
            fraction: 0.25,
        },
        Family::PartialFourier {
            rows: true,
            pf_fraction: 0.75,
            center_fraction: 0.03,
        },
        Family::LowPass { fraction: 0.1 },
        Family::LearnedFallback { fraction: 0.25 },
    ]
}

#[test]
fn a_batch_is_bitwise_the_same_at_any_thread_count() {
    let s = Stream::from_seed(7);
    for f in families() {
        let mut one = vec![0u8; 6 * 33 * 40];
        batch_into(&f, 33, 40, &s, 11, &mut one, 1).unwrap();
        for t in [3, 4, 8] {
            let mut many = vec![0u8; 6 * 33 * 40];
            batch_into(&f, 33, 40, &s, 11, &mut many, t).unwrap();
            assert_eq!(one, many, "{f:?} at {t} threads");
        }
        assert!(one.iter().any(|&v| v != 0), "{f:?} drew an empty mask");
    }
}

#[test]
fn non_finite_parameters_never_panic() {
    let s = Stream::from_seed(1);
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.0] {
        let fams = [
            Family::RandomCartesian {
                core_fraction: x,
                fraction: x,
            },
            Family::Linear {
                core_fraction: x,
                fraction: x,
            },
            Family::UniformCartesian {
                rows: true,
                center_fraction: x.abs().min(1.0),
                fraction: x,
            },
            Family::DensityNested {
                line_rows: Some(true),
                core_fraction: x,
                fraction: x,
                density_power: 2.0,
            },
            Family::LowPass { fraction: x },
        ];
        for f in fams {
            let mut m = vec![0u8; 16 * 16];
            if let Ok(d) = f.draw(16, 16, &s, 0) {
                let _ = f.mask_into(16, 16, &d, &mut m);
            }
        }
        let _ = LinePlan::loader(32, x.abs().min(1.0), x, Some(2.0)).draw(&s, 0);
        let _ = Ladder::new(&[0], &[0], 1, 1, 1, &[0]).map(|l| l.sample_count(x));
    }
    let mut m = vec![0u8; 4];
    assert!(
        Family::Nested {
            core_fraction: 0.0,
            fraction: 0.5
        }
        .mask_into(
            2,
            2,
            &Draws {
                perm: vec![0, 1, 2, 9],
                ..Draws::default()
            },
            &mut m
        )
        .is_err()
    );
}

#[test]
fn trajectory_rasters_stay_on_the_grid_and_kappa_zero_is_a_line() {
    let (t, q) = traj::golden_radial_ordering(32, 24);
    assert_eq!((q, t.kx.len()), (32, 4 * 32 * 32));
    let (r, c) = traj::bin_indices(&t, 32, 24);
    assert!(r.iter().all(|&v| (0..32).contains(&v)) && c.iter().all(|&v| (0..24).contains(&v)));
    assert_eq!(
        super::super::kernels::math::axis::linspace_f32(-1.0, 1.0, 5),
        [-1.0, -0.5, 0.0, 0.5, 1.0]
    );
    let tr = sle::traces(0.0, 8, &[0.3; 8]).unwrap();
    assert!(tr.as_chunks::<2>().0.iter().all(|p| p[0] == 0.0));
    assert!(
        tr.as_chunks::<2>()
            .0
            .iter()
            .zip(tr.as_chunks::<2>().0.iter().skip(1))
            .all(|(a, b)| b[1] > a[1])
    );
}
