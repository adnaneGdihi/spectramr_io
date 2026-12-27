//! Closed forms: Bloch and two-pool steady states, the observed T1, small matrices.

use super::matrix::Mat;
use super::*;
use std::f64::consts::{PI, TAU};

pub(super) const T1: f32 = 1000.0;
pub(super) const T2: f32 = 80.0;

/// A continuous wave of 60 s, so that every pool is steady at its end.
pub(super) fn continuous(images: Vec<[f64; 2]>) -> Spec {
    Spec {
        field_t: 3.0,
        solutes: vec![],
        bound_t1_s: 1.0,
        lineshape: Lineshape::SuperLorentzian,
        pulse: vec![1.0],
        step_s: 60.0,
        pulses: 1,
        gap_s: 0.0,
        delay_s: 0.0,
        tr_s: 60.0,
        flip_deg: 90.0,
        steady: false,
        images,
        fields: vec![],
    }
}

/// One cell of the pools `rows`.
fn one(spec: &Spec, rows: &[f32], b0: f32) -> Vec<f64> {
    let maps = Maps {
        t1_ms: &[T1],
        t2_ms: &[T2],
        pd: &[1.0],
        ppm: &[0.0],
        b0_hz: &[b0],
        b1: &[1.0],
        pools: rows,
    };
    let got = prepare(spec, &maps, 1).unwrap();
    got.iter().map(|v| f64::from(*v)).collect()
}

pub(super) fn near(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() <= tol, "{a} is not {b} within {tol}");
}

/// Rate of direct saturation of water, `w1^2 T2 / (1 + (dw T2)^2)`.
fn direct(ppm: f64, b1: f64) -> f64 {
    let (w1, dw) = (TAU * GAMMA * b1, TAU * GAMMA * 3.0 * ppm);
    let t2 = f64::from(T2) * 1e-3;
    w1 * w1 * t2 / (1.0 + (dw * t2) * (dw * t2))
}

#[test]
fn water_alone_has_the_steady_state_of_the_bloch_equations() {
    let images = vec![[0.0, 0.5], [0.3, 1.0], [-2.0, 2.0], [50.0, 2.0], [1.0, 0.0]];
    let got = one(&continuous(images.clone()), &[0.0; 4], 0.0);
    for (g, [ppm, b1]) in got.iter().zip(images) {
        near(*g, 1.0 / (1.0 + direct(ppm, b1)), 2e-7);
    }
}

#[test]
fn the_field_moves_the_water_line() {
    let hz = 0.5 * GAMMA * 3.0;
    let at = |ppm: f64, b0: f32| one(&continuous(vec![[ppm, 1.0]]), &[0.0; 4], b0)[0];
    near(at(0.5, hz as f32), at(0.0, 0.0), 1e-6);
    near(at(1.5, hz as f32), at(1.0, 0.0), 1e-6);
}

#[test]
fn two_pools_have_their_closed_steady_state() {
    let (ratio, k, t2b) = (0.139, 23.0, 10.0);
    let rows = [ratio as f32, k as f32, t2b as f32, 0.0];
    for (ppm, b1) in [(20.0, 3.0), (100.0, 5.0), (-60.0, 1.0), (4.0, 2.0)] {
        let spec = continuous(vec![[ppm, b1]]);
        let ratio = f64::from(rows[0]);
        let (seen, r1b) = (1.0, 1.0);
        let r1a = seen - ratio * k * (r1b - seen) / (r1b - seen + k);
        let w1 = TAU * GAMMA * b1;
        let rf = PI * w1 * w1 * spec.lineshape.g(ppm * GAMMA * 3.0, t2b * 1e-6);
        let bound = r1b + k + rf;
        let want = (r1a + k * ratio * r1b / bound)
            / (r1a + direct(ppm, b1) + ratio * k - ratio * k * k / bound);
        near(one(&spec, &rows, 0.0)[0], want, 2e-7);
    }
}

#[test]
fn the_bound_line_is_centred_at_its_own_shift() {
    // Far from water direct saturation is even in the offset, so what is left is the bound pool's.
    let z = |shift: f32, ppm: f64| {
        let rows = [0.139, 23.0, 10.0, shift];
        one(&continuous(vec![[ppm, 0.7]]), &rows, 0.0)[0]
    };
    for (shift, off) in [(-2.34f32, 3.0), (-2.34, 8.0), (-2.34, 30.0), (1.5, 20.0)] {
        // Lower on the side of the shift, on either side of the parabola's edge (7.8 ppm).
        let (toward, away) = (
            off * f64::from(shift).signum(),
            -off * f64::from(shift).signum(),
        );
        assert!(z(shift, toward) < z(shift, away), "{shift} {off}");
        near(z(shift, toward), z(-shift, away), 1e-7);
    }
    // At its centre, on resonance with nothing else, the pool absorbs the most.
    let spec = continuous(vec![[0.0, 1.0]]);
    let g = |ppm: f64| spec.lineshape.g((ppm + 2.34) * GAMMA * 3.0, 10e-6);
    assert!(g(-2.34) > g(-2.0) && g(-2.34) > g(-2.7) && g(-2.0) > g(0.0));
}

#[test]
fn a_mirrored_pulse_is_the_product_of_its_steps() {
    let of = |pulse: Vec<f64>| Spec {
        step_s: 0.004,
        tr_s: 1.0,
        pulse,
        ..continuous(vec![[1.0, 2.0]])
    };
    let rows = [0.139, 23.0, 10.0, -2.34];
    for half in [vec![0.3, 1.1], vec![0.3, 1.1, 1.4]] {
        for middle in [vec![], vec![1.6]] {
            let whole: Vec<f64> =
                [half.clone(), middle, half.iter().rev().copied().collect()].concat();
            let mirrored = of(whole.clone());
            assert!(mirrored.mirrored());
            // The same field with every step cut unevenly in two reads differently backwards.
            let mut cut: Vec<f64> = whole.iter().flat_map(|v| [*v, *v]).collect();
            cut[0] *= 1.0 + 1e-13;
            let plain = Spec {
                step_s: 0.002,
                ..of(cut)
            };
            assert!(!plain.mirrored());
            near(
                one(&mirrored, &rows, 0.0)[0],
                one(&plain, &rows, 0.0)[0],
                1e-7,
            );
        }
    }
}

#[test]
fn no_pool_and_no_power_is_the_engine_s_single_pool_exactly() {
    for steady in [true, false] {
        let spec = Spec {
            steady,
            step_s: 0.01,
            tr_s: 0.03,
            flip_deg: 12.0,
            ..continuous(vec![[10.0, 0.0]])
        };
        assert_eq!(one(&spec, &[0.0; 4], 0.0), [1.0]);
    }
}

#[test]
fn the_slowest_rate_of_the_pools_is_the_observed_one() {
    // The recovery of a train that emptied everything ends at the observed rate.
    let spec = |delay: f64| Spec {
        delay_s: delay,
        tr_s: 200.0,
        step_s: 20.0,
        ..continuous(vec![[0.0, 50.0]])
    };
    let rows = [0.139, 23.0, 10.0, 0.0];
    let left = |delay: f64| 1.0 - one(&spec(delay), &rows, 0.0)[0];
    near(
        left(2.0) / left(1.0),
        (-1.0f64 / (f64::from(T1) * 1e-3)).exp(),
        1e-5,
    );
}

#[test]
fn an_exchanging_solute_saturates_water_at_its_own_side_only() {
    let mut spec = continuous(vec![[3.5, 1.0], [-3.5, 1.0]]);
    spec.solutes.push(Solute {
        ppm: 3.5,
        t1_s: 1.0,
        t2_s: 0.1,
    });
    let got = one(&spec, &[0.0, 0.0, 0.0, 0.0, 72.0 / 111e3, 30.0], 0.0);
    near(got[1], 1.0 / (1.0 + direct(-3.5, 1.0)), 2e-4);
    assert!(got[1] - got[0] > 5e-3, "{got:?}");
}

#[test]
fn a_train_is_its_pulses_and_gaps() {
    // Two pulses without a gap are one of twice the length; steps are one pulse.
    let of = |steps: usize, pulses: usize| Spec {
        pulse: vec![1.0; steps],
        step_s: 0.12 / (steps * pulses) as f64,
        pulses,
        tr_s: 1.0,
        ..continuous(vec![[2.0, 2.0]])
    };
    let rows = [0.139, 23.0, 10.0, 0.0];
    let whole = one(&of(1, 1), &rows, 0.0)[0];
    for (steps, pulses) in [(1, 2), (3, 1), (2, 5), (1, 12)] {
        near(one(&of(steps, pulses), &rows, 0.0)[0], whole, 2e-7);
    }
}

#[test]
fn the_exponential_of_a_damped_rotation() {
    let (w, r, t) = (4e4, 25.0, 0.5);
    let mut a = Mat::zero(3);
    a.set(0, 0, -r);
    a.set(1, 1, -r);
    a.set(0, 1, -w);
    a.set(1, 0, w);
    a.set(1, 2, 7.0);
    let e = a.exp(t);
    let damp = (-r * t).exp();
    near(e.at(0, 0), damp * (w * t).cos(), 1e-12);
    near(e.at(1, 0), damp * (w * t).sin(), 1e-12);
    near(e.at(2, 2), 1.0, 1e-9);
    let p = a.exp(t / 8.0).power(8);
    near(p.at(1, 2), e.at(1, 2), 1e-12);
}

#[test]
fn threads_change_nothing_and_bad_cells_are_named() {
    let spec = continuous(vec![[2.0, 1.0], [3.0, 2.0]]);
    let n = 37;
    let t1: Vec<f32> = (0..n).map(|i| 500.0 + 40.0 * i as f32).collect();
    let (t2, zero, one) = (vec![70f32; n], vec![0f32; n], vec![1f32; n]);
    let mut pools = vec![0.1f32; n];
    pools.extend(vec![30f32; n]);
    pools.extend(vec![10f32; n]);
    pools.extend(vec![-2f32; n]);
    let mut pd = vec![1f32; n];
    pd[3] = 0.0;
    let maps = |pd| Maps {
        t1_ms: &t1,
        t2_ms: &t2,
        pd,
        ppm: &zero,
        b0_hz: &zero,
        b1: &one,
        pools: &pools,
    };
    let got = prepare(&spec, &maps(&pd), 1).unwrap();
    assert_eq!(got, prepare(&spec, &maps(&pd), 5).unwrap());
    assert_eq!((got[3], got[n + 3]), (1.0, 1.0));
    let mut broken = pd.clone();
    broken[5] = f32::NAN;
    let e = prepare(&spec, &maps(&broken), 2).unwrap_err().to_string();
    assert!(e.contains("non-finite"), "{e}");
    let fast = Spec {
        bound_t1_s: 1.0,
        ..spec
    };
    let m = Maps {
        t1_ms: &[20.0],
        t2_ms: &[10.0],
        pd: &[1.0],
        ppm: &[0.0],
        b0_hz: &[0.0],
        b1: &[1.0],
        pools: &[0.1, 30.0, 10.0, 0.0],
    };
    let e = prepare(&fast, &m, 1).unwrap_err().to_string();
    assert!(e.contains("observed T1"), "{e}");
}

#[test]
fn a_train_longer_than_the_repetition_is_refused() {
    let spec = Spec {
        tr_s: 59.0,
        ..continuous(vec![[2.0, 1.0]])
    };
    let e = spec.check().unwrap_err().to_string();
    assert!(e.contains("do not fit in a TR"), "{e}");
}
