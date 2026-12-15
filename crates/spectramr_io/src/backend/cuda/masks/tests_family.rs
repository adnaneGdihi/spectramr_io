//! The device families, timestep masks, cascade nesting and budget against the host, bitwise per
//! (seed, index). Each test skips when the machine has no GPU. A planted comparison shows the
//! check can fail: a different seed must change a mask.

use super::family::{self, Buffers, Call, MODULE};
use super::tests::{buf, gpu, up};
use super::timestep;
use crate::backend::cuda::runtime::rt::Launch;
use crate::masks::family::Family;
use crate::masks::learned::Pattern;
use crate::masks::schedule::Schedule;
use crate::masks::timestep::Scheduled;
use crate::rng::Stream;
use std::sync::Arc;

const T: usize = 6;

fn cases() -> Vec<Family> {
    let pattern = Arc::new(Pattern {
        path: "p".into(),
        shape: [5, 7],
        bits: (0..35).map(|i| u8::from(i % 3 == 0)).collect(),
    });
    vec![
        Family::RandomCartesian {
            core_fraction: 0.04,
            fraction: 1.0,
        },
        Family::Linear {
            core_fraction: 0.03,
            fraction: 1.0,
        },
        Family::Nested {
            core_fraction: 0.03,
            fraction: 1.0,
        },
        Family::UniformCartesian {
            rows: true,
            center_fraction: 0.08,
            fraction: 1.0,
        },
        Family::UniformCartesian {
            rows: false,
            center_fraction: 0.08,
            fraction: 1.0,
        },
        Family::VdCartesian1d {
            rows: true,
            center_fraction: 0.08,
            current_center_fraction: 0.08,
            fraction: 1.0,
            density_power: 2.0,
        },
        Family::VdCartesian1d {
            rows: false,
            center_fraction: 0.06,
            current_center_fraction: 0.06,
            fraction: 1.0,
            density_power: 3.0,
        },
        Family::Vd2dGaussian {
            core_fraction: 0.04,
            fraction: 1.0,
            sigma_scaling: 0.5,
        },
        Family::VariableDensity {
            core_fraction: 0.03,
            fraction: 1.0,
            density_power: 2.0,
        },
        Family::VariableDensity {
            core_fraction: 0.03,
            fraction: 1.0,
            density_power: 3.0,
        },
        Family::DensityNested {
            line_rows: None,
            core_fraction: 0.03,
            fraction: 1.0,
            density_power: 2.0,
        },
        Family::DensityNested {
            line_rows: Some(true),
            core_fraction: 0.1,
            fraction: 1.0,
            density_power: 2.0,
        },
        Family::DensityNested {
            line_rows: Some(false),
            core_fraction: 0.1,
            fraction: 1.0,
            density_power: 2.0,
        },
        Family::Cava {
            center_fraction: 0.04,
            fraction: 1.0,
        },
        Family::PartialFourier {
            rows: true,
            pf_fraction: 0.7,
            center_fraction: 0.04,
        },
        Family::PartialFourier {
            rows: false,
            pf_fraction: 0.6,
            center_fraction: 0.02,
        },
        Family::LowPass { fraction: 1.0 },
        Family::LearnedPattern { pattern },
    ]
}

fn ladder(min_center: Option<f64>) -> Schedule {
    Schedule::new("linear", T, 1.0, 8.0, 2.0, None, min_center).unwrap()
}

/// The device masks of `steps` x `indices` of `s`, and the status words.
fn device(
    l: &Launch,
    s: &Scheduled,
    (h, w): (usize, usize),
    seed: u64,
    (steps, indices): (&[i64], &[u64]),
) -> (Vec<u8>, Vec<i32>) {
    let d = s.device_family(h, w).unwrap();
    let b = steps.len();
    let tab: Vec<f64> = [d.fraction.clone(), d.center.clone()].concat();
    let table = if d.table.is_empty() {
        0
    } else {
        up(l, &d.table)
    };
    let pattern = d
        .pattern
        .as_ref()
        .map_or((0, 0, 0), |p| (p.shape[0], p.shape[1], up(l, &p.bits)));
    let (out, status, aux) = (buf(b * h * w), buf(4 * b), buf(16 * b));
    let scratch = buf(family::scratch_bytes(h, w, b));
    let bufs = Buffers {
        seed,
        steps: up(l, steps),
        indices: up(l, indices),
        tab: up(l, &tab),
        table,
        pattern,
        out,
        status,
        aux,
        scratch,
    };
    let call = Call {
        kind: d.kind,
        rows: d.rows,
        h,
        w,
        batch: b,
        nsteps: T,
        scalars: d.scalars,
    };
    family::run(l, &call, &bufs, family::scratch_bytes(h, w, b)).unwrap();
    (l.read(out, b * h * w).unwrap(), l.read(status, b).unwrap())
}

fn host(
    s: &Scheduled,
    (h, w): (usize, usize),
    seed: u64,
    steps: &[i64],
    indices: &[u64],
) -> Vec<u8> {
    let mut out = vec![0u8; steps.len() * h * w];
    s.batch_into(
        (h, w),
        &Stream::from_owner_seed(seed),
        steps,
        indices,
        &[],
        &mut out,
        2,
    )
    .unwrap();
    out
}

#[test]
fn device_families_are_the_hosts_per_seed_and_index() {
    let Some(_g) = gpu() else { return };
    let l = Launch::new(&MODULE, 0, 0).unwrap();
    let steps: Vec<i64> = (0..T as i64).chain([2, 5, 0]).collect();
    let indices: Vec<u64> = (0..T as u64).map(|_| 3).chain([9, 10, 1 << 31]).collect();
    for hw in [(33, 40), (40, 31)] {
        for f in cases() {
            for min_center in [None, Some(0.02)] {
                let s = Scheduled {
                    family: f.clone(),
                    schedule: ladder(min_center),
                };
                for seed in [7, 0xDEAD_BEEF_1234_5678] {
                    let (got, st) = device(&l, &s, hw, seed, (&steps, &indices));
                    assert!(st.iter().all(|&c| c == 0), "{f:?} {hw:?}: status {st:?}");
                    assert_eq!(
                        got,
                        host(&s, hw, seed, &steps, &indices),
                        "{f:?} {hw:?} seed {seed}"
                    );
                }
            }
        }
    }
}

#[test]
fn planted_a_different_seed_changes_the_masks() {
    let Some(_g) = gpu() else { return };
    let l = Launch::new(&MODULE, 0, 0).unwrap();
    let f = Family::Nested {
        core_fraction: 0.03,
        fraction: 1.0,
    };
    let s = Scheduled {
        family: f,
        schedule: ladder(None),
    };
    let (steps, idx) = ([3i64], [0u64]);
    let (a, _) = device(&l, &s, (33, 40), 1, (&steps, &idx));
    assert_ne!(a, host(&s, (33, 40), 2, &steps, &idx));
}

#[test]
fn a_timestep_outside_the_schedule_sets_the_status() {
    let Some(_g) = gpu() else { return };
    let l = Launch::new(&MODULE, 0, 0).unwrap();
    let s = Scheduled {
        family: cases().remove(0),
        schedule: ladder(None),
    };
    let (_, st) = device(&l, &s, (33, 40), 1, (&[1, T as i64, -1], &[0, 0, 0]));
    assert_eq!(st, vec![0, 1, 1]);
}

#[test]
fn the_cascade_nests_as_the_host_and_reports_a_collapse() {
    let Some(_g) = gpu() else { return };
    let l = Launch::new(&MODULE, 0, 0).unwrap();
    let (h, w) = (33, 40);
    let s = Scheduled {
        family: cases().remove(0),
        schedule: ladder(None),
    };
    let steps: Vec<i64> = (0..T as i64).collect();
    let idx = vec![4u64; T];
    let d = s.device_family(h, w).unwrap();
    let tab: Vec<f64> = [d.fraction.clone(), d.center.clone()].concat();
    let (out, status, aux, counts) = (buf(T * h * w), buf(4 * T), buf(16 * T), buf(8 * T));
    let bufs = Buffers {
        seed: 5,
        steps: up(&l, &steps),
        indices: up(&l, &idx),
        tab: up(&l, &tab),
        table: 0,
        pattern: (0, 0, 0),
        out,
        status,
        aux,
        scratch: buf(family::scratch_bytes(h, w, T)),
    };
    let call = Call {
        kind: d.kind,
        rows: false,
        h,
        w,
        batch: T,
        nsteps: T,
        scalars: d.scalars,
    };
    family::run(&l, &call, &bufs, family::scratch_bytes(h, w, T)).unwrap();
    timestep::nest(&l, out, (T, h * w), 0.9, counts, (status, aux)).unwrap();
    let got: Vec<u8> = l.read(out, T * h * w).unwrap();
    let mut nested = vec![0u8; T * h * w];
    let host = s.cascade_into(
        (h, w),
        &Stream::from_owner_seed(5),
        4,
        Some(0.9),
        &mut nested,
        2,
    );
    let st: Vec<i32> = l.read(status, T).unwrap();
    assert_eq!(host.is_err(), st.contains(&4), "{st:?}");
    if host.is_ok() {
        assert_eq!(got, nested);
    }
}
