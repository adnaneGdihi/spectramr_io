//! The host half of the device masks: kind codes against `family.cu`, the per-timestep tables and
//! the weights table against the host owner, each with a planted violation.

use super::device_family::{KINDS, kind_code};
use super::family::Family;
use super::schedule::Schedule;
use super::timestep::Scheduled;

const CU: &str = include_str!("../backend/cuda/masks/family.cu");

fn defines(src: &str) -> Vec<(String, u32)> {
    src.lines()
        .filter_map(|l| l.strip_prefix("#define FK_"))
        .filter_map(|l| {
            let (n, v) = l.split_once(' ')?;
            Some((n.to_string(), v.trim().parse().ok()?))
        })
        .collect()
}

fn agree(src: &str) -> bool {
    let d = defines(src);
    d.len() == KINDS.len()
        && KINDS
            .iter()
            .all(|(n, c)| d.contains(&((*n).to_string(), *c)))
}

fn sched(family: Family) -> Scheduled {
    let schedule = Schedule::new("linear", 6, 1.0, 8.0, 2.0, None, Some(0.02)).unwrap();
    Scheduled { family, schedule }
}

fn uniform() -> Family {
    Family::UniformCartesian {
        rows: false,
        center_fraction: 0.08,
        fraction: 1.0,
    }
}

#[test]
fn the_kind_codes_are_the_kernels_defines() {
    assert!(agree(CU));
    assert_eq!(kind_code("RANDOM"), 0);
    assert_eq!(kind_code("absent"), u32::MAX);
}

#[test]
fn planted_a_renumbered_kind_is_seen() {
    assert!(!agree(
        &CU.replace("#define FK_VD2D 5", "#define FK_VD2D 15")
    ));
    assert!(!agree(&CU.replace("#define FK_LEARNED 12\n", "")));
}

#[test]
fn the_step_tables_are_the_schedules_at_every_timestep() {
    let s = sched(uniform());
    let d = s.device_family(33, 40).unwrap();
    assert_eq!(
        (d.kind, d.rows, d.fraction.len()),
        (kind_code("UNIFORM"), false, 6)
    );
    for t in 0..6 {
        let Family::UniformCartesian {
            center_fraction,
            fraction,
            ..
        } = s.at(t).unwrap()
        else {
            unreachable!()
        };
        assert_eq!(
            (d.fraction[t as usize], d.center[t as usize]),
            (fraction, center_fraction)
        );
    }
    assert!(
        d.center[5] < d.center[0],
        "the ACS shrinks along the ladder"
    );
}

#[test]
fn the_weights_table_is_zero_in_the_core_and_positive_outside_it() {
    let f = Family::Vd2dGaussian {
        core_fraction: 0.04,
        fraction: 0.3,
        sigma_scaling: 0.5,
    };
    let (h, w) = (33, 40);
    let t = f.table(h, w).unwrap();
    assert_eq!(t.len(), h * w);
    let centre = (h / 2) * w + w / 2;
    assert_eq!(t[centre], 0.0);
    assert!(t.iter().filter(|&&v| v > 0.0).count() > h * w / 2);
    assert!(sched(f).device_family(h, w).unwrap().table == t);
    assert!(
        Family::Linear {
            core_fraction: 0.1,
            fraction: 0.2
        }
        .table(h, w)
        .unwrap()
        .is_empty()
    );
}

#[test]
fn partial_fourier_outside_its_range_raises_before_any_launch() {
    let bad = |pf| {
        sched(Family::PartialFourier {
            rows: true,
            pf_fraction: pf,
            center_fraction: 0.04,
        })
        .device_family(33, 40)
    };
    assert!(bad(0.75).is_ok());
    assert!(bad(0.4).is_err(), "planted: a fraction under one half");
    assert!(bad(1.2).is_err(), "planted: a fraction over one");
}

#[test]
fn line_density_nested_is_its_own_kind_with_its_axis() {
    let f = |line_rows| Family::DensityNested {
        line_rows,
        core_fraction: 0.04,
        fraction: 0.3,
        density_power: 2.0,
    };
    let (a, b) = (
        sched(f(None)).device_family(33, 40).unwrap(),
        sched(f(Some(true))).device_family(33, 40).unwrap(),
    );
    assert_eq!((a.kind, a.table.len()), (kind_code("DNESTED"), 33 * 40));
    assert_eq!(
        (b.kind, b.rows, b.table.len()),
        (kind_code("DNESTED_LINES"), true, 33)
    );
}
