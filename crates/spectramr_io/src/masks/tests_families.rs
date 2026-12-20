//! The trajectory, Poisson-disk and multi-mask families: nesting along a ladder, the owner's
//! refusals, the draw as a function of `(seed, index)`, the owner's draws replayed, the device
//! plan, each with a planted violation the check must see.

use super::super::rng::Stream;
use super::device_family::kind_code;
use super::family::{Draws, Family};
use super::schedule::Schedule;
use super::tests_t::{HW, T, cascade, counts, is_nested, sched};
use super::timestep::Scheduled;
use super::traj_family::Sweep;

fn stream(seed: u64) -> Stream {
    Stream::from_owner_seed(seed)
}

fn radial() -> Family {
    Family::Trajectory {
        sweep: Sweep::Radial,
        core_fraction: 0.04,
        fraction: 1.0,
    }
}

fn spiral() -> Family {
    Family::Trajectory {
        sweep: Sweep::Spiral {
            turns: 4.0,
            per_arm: 256,
        },
        core_fraction: 0.04,
        fraction: 1.0,
    }
}

fn disk() -> Family {
    Family::PoissonDisk {
        center_fraction: 0.04,
        fraction: 1.0,
        min_radius: 2,
        max_density: 1.0,
    }
}

fn ladder_from(r: f64) -> Schedule {
    Schedule::new("linear", T, r, 8.0, 2.0, None, None).unwrap()
}

#[test]
fn a_trajectory_ladder_nests_and_hits_its_budget_to_the_bin() {
    for f in [radial(), spiral()] {
        let s = Scheduled {
            family: f,
            schedule: ladder_from(2.0),
        };
        let c = cascade(&s, 5, 0, None);
        assert!(is_nested(&c), "a prefix of one ordering nests");
        for (t, n) in counts(&c).into_iter().enumerate() {
            let want = (HW.0 * HW.1) as f64 * s.schedule.fraction(t as i64).unwrap();
            assert!(
                n >= (want - 1e-9).ceil() as usize,
                "rung {t} keeps {n} of {want}"
            );
        }
        assert_eq!(
            cascade(&s, 5, 0, None),
            cascade(&s, 9, 3, None),
            "no draw: any (seed, index)"
        );
    }
}

#[test]
fn the_identity_rung_is_every_bin() {
    let s = sched(radial(), "linear");
    let c = cascade(&s, 1, 0, None);
    assert!(
        c[..HW.0 * HW.1].iter().all(|&v| v == 1),
        "R = 1 is fully sampled"
    );
}

#[test]
fn a_rung_a_trajectory_cannot_cover_is_refused_when_the_family_is_resolved() {
    let s = Scheduled {
        family: spiral(),
        schedule: Schedule::new("linear", T, 1.1, 8.0, 2.0, None, None).unwrap(),
    };
    let e = s.at(0).unwrap_err().to_string();
    assert!(e.contains("spiral") && e.contains("R="), "{e}");
}

#[test]
fn the_core_is_the_floor_capped_by_the_tightest_budget() {
    let at = |floor| {
        let sc = Schedule::new("linear", T, 2.0, 8.0, 2.0, None, floor).unwrap();
        match (Scheduled {
            family: radial(),
            schedule: sc,
        })
        .at(3)
        .unwrap()
        {
            Family::Trajectory { core_fraction, .. } => core_fraction,
            _ => unreachable!(),
        }
    };
    assert_eq!(at(None), 0.04);
    assert_eq!(at(Some(0.02)), 0.02);
}

#[test]
fn the_owners_samples_replay_to_the_native_mask() {
    let (h, w) = (24, 20);
    let f = Family::Trajectory {
        sweep: Sweep::Radial,
        core_fraction: 0.05,
        fraction: 0.4,
    };
    let (mut native, mut given) = (vec![0u8; h * w], vec![0u8; h * w]);
    f.mask_into(h, w, &Draws::default(), &mut native).unwrap();
    let (t, _) = super::spec::Spec::GoldenRadial { h, w }.build().unwrap();
    let (r, c) = super::traj::bin_indices(&t, h, w);
    let bins = r.iter().zip(&c).map(|(&r, &c)| r * w as i64 + c).collect();
    let d = Draws {
        ranking: bins,
        ..Draws::default()
    };
    f.mask_into(h, w, &d, &mut given).unwrap();
    assert_eq!(native, given);
    let short = Draws {
        ranking: d.ranking[..8].to_vec(),
        ..Draws::default()
    };
    f.mask_into(h, w, &short, &mut given)
        .expect_err("planted: eight spokes cannot reach 40% of the grid");
}

fn nearest_pair(m: &[u8], (h, w): (usize, usize)) -> i64 {
    let pts: Vec<(i64, i64)> = (0..h * w)
        .filter(|&i| m[i] != 0)
        .map(|i| ((i / w) as i64, (i % w) as i64))
        .collect();
    let mut best = i64::MAX;
    for (k, a) in pts.iter().enumerate() {
        for b in &pts[k + 1..] {
            best = best.min((a.0 - b.0).pow(2) + (a.1 - b.1).pow(2));
        }
    }
    best
}

#[test]
fn a_poisson_disk_ladder_nests_keeps_its_budget_and_is_a_function_of_seed_and_index() {
    let s = Scheduled {
        family: disk(),
        schedule: ladder_from(2.0),
    };
    let c = cascade(&s, 7, 2, None);
    assert!(is_nested(&c));
    for (t, n) in counts(&c).into_iter().enumerate() {
        let want = ((HW.0 * HW.1) as f64 * s.schedule.fraction(t as i64).unwrap()).round_ties_even()
            as usize;
        assert_eq!(
            n,
            want.max(1),
            "rung {t}: the owner tops up to the exact budget"
        );
    }
    assert_eq!(c, cascade(&s, 7, 2, None));
    assert_ne!(c, cascade(&s, 7, 3, None));
    assert_ne!(c, cascade(&s, 8, 2, None));
}

#[test]
fn the_thrown_points_keep_the_radius_apart() {
    let (h, w) = (40, 40);
    let order = super::poisson_disk::master((h, w), (0.04, 3, 1.0), 120, &stream(4), 0).unwrap();
    let mut m = vec![0u8; h * w];
    order.iter().for_each(|&i| m[i as usize] = 1);
    assert!(
        (100..=120).contains(&order.len()),
        "the dart budget nearly fills the need"
    );
    assert!(nearest_pair(&m, (h, w)) >= 9, "radius 3 apart");
    let mut crowded = m.clone();
    let near = order[0] as usize + 1;
    crowded[near] = 1;
    assert!(
        nearest_pair(&crowded, (h, w)) < 9,
        "planted: a point next to a point"
    );
}

#[test]
fn a_shorter_throw_is_the_prefix_of_a_longer_one_whatever_the_order_asked() {
    let k = ((40, 40), (0.04, 3, 1.0));
    let st = stream(11);
    let short = super::poisson_disk::master(k.0, k.1, 40, &st, 5).unwrap();
    let long = super::poisson_disk::master(k.0, k.1, 110, &st, 5).unwrap();
    let again = super::poisson_disk::master(k.0, k.1, 40, &st, 5).unwrap();
    assert_eq!(short.len(), 40);
    assert_eq!(&long[..40], &short[..]);
    assert_eq!(again, short);
    assert_ne!(
        long,
        super::poisson_disk::master(k.0, k.1, 110, &st, 6).unwrap(),
        "planted: another index"
    );
}

#[test]
fn the_owners_master_pattern_replays_skipping_what_the_patch_already_set() {
    let (h, w) = (8, 8);
    let f = Family::PoissonDisk {
        center_fraction: 0.0,
        fraction: 0.25,
        min_radius: 2,
        max_density: 1.0,
    };
    // Without an ACS the owner's throw may land on DC (bin 36), which the patch has set.
    let d = Draws {
        ranking: [vec![36], (0..20).collect()].concat(),
        budget: (0..64).rev().collect(),
        ..Draws::default()
    };
    let mut m = vec![0u8; 64];
    f.mask_into(h, w, &d, &mut m).unwrap();
    let set: Vec<usize> = (0..64).filter(|&i| m[i] != 0).collect();
    let want: Vec<usize> = [(0..15).collect(), vec![36]].concat();
    assert_eq!(
        set, want,
        "DC, then the first 15 unset points: round(64 / 4) bins"
    );
    assert_ne!(
        set.len(),
        15,
        "planted: counting the set DC against the budget keeps 15"
    );
}

#[test]
fn multi_mask_is_uniform_cartesian_along_y_at_even_steps_and_x_at_odd() {
    let multi = |t| {
        let s = sched(
            Family::MultiMask {
                rows: true,
                center_fraction: 0.08,
                fraction: 1.0,
            },
            "linear",
        );
        let mut out = vec![0u8; HW.0 * HW.1];
        s.batch_into(HW, &stream(3), &[t], &[1], &[], &mut out, 1)
            .unwrap();
        out
    };
    let uniform = |t, rows| {
        let s = sched(
            Family::UniformCartesian {
                rows,
                center_fraction: 0.08,
                fraction: 1.0,
            },
            "linear",
        );
        let mut out = vec![0u8; HW.0 * HW.1];
        s.batch_into(HW, &stream(3), &[t], &[1], &[], &mut out, 1)
            .unwrap();
        out
    };
    for t in [2, 5, 6, 9] {
        assert_eq!(multi(t), uniform(t, t % 2 == 0), "t = {t}");
    }
    assert_ne!(multi(4), uniform(4, false), "planted: the wrong axis");
}

#[test]
fn the_device_plan_of_a_trajectory_is_the_first_hit_table_and_the_prefix_per_rung() {
    let s = Scheduled {
        family: radial(),
        schedule: ladder_from(2.0),
    };
    let d = s.device_family(24, 20).unwrap();
    assert_eq!(
        (d.kind, d.table.len(), d.center.len()),
        (kind_code("TRAJ"), 480, T)
    );
    for t in 0..T {
        let mut host = vec![0u8; 480];
        s.batch_into((24, 20), &stream(1), &[t as i64], &[0], &[], &mut host, 1)
            .unwrap();
        let device: Vec<u8> = d.table.iter().map(|&f| u8::from(f < d.center[t])).collect();
        assert_eq!(host, device, "rung {t}");
    }
    let m = Scheduled {
        family: Family::MultiMask {
            rows: true,
            center_fraction: 0.08,
            fraction: 1.0,
        },
        schedule: ladder_from(2.0),
    };
    assert_eq!(m.device_family(24, 20).unwrap().kind, kind_code("MULTI"));
}
