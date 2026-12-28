//! The closed forms of the ventricle against sums over its angle and height.

use super::super::shape::Con;
use super::super::wall::window;
use super::*;
use std::f64::consts::PI;

fn function(region: Motion, ejection: Option<(f64, f64)>) -> Function {
    Function {
        ejection,
        cavity: 1.1,
        wall: 0.9,
        region,
        scar: 0.6,
        border_deg: 25.0,
    }
}

fn region(chronic: bool) -> Region {
    Region {
        mid: 0.4,
        half: 0.7,
        depth: 0.8,
        chronic,
        thick: None,
    }
}

/// The volume in ml summed over small steps of the angle and the height, from the same primitive
/// the renderer paints.
fn counted(v: &Ventricle, outer: bool) -> f64 {
    let (n, m) = (720, 400);
    let end = v.end(outer);
    let turn = v.region.map_or([0.0, 0.0, 1.0], |m| m.window);
    let mut sum = 0.0;
    for j in 0..m {
        let dz = ((j as f64 + 0.5) / m as f64 * 2.0 - 1.0) * end;
        let Con::Wall { square, .. } = v.solid([0.0; 3], dz, outer) else {
            panic!("not a wall")
        };
        for i in 0..n {
            let angle = (i as f64 + 0.5) / n as f64 * 2.0 * PI;
            let off = (angle - turn[0]).rem_euclid(2.0 * PI);
            let w = window(off.min(2.0 * PI - off), turn[1], turn[2]);
            let r2 = square[0] + w * (square[1] + w * square[2]);
            sum += 0.5 * r2;
        }
    }
    sum * (2.0 * PI / n as f64) * (2.0 * end / m as f64) * 1e-3
}

#[test]
fn volumes_are_the_sums_of_what_is_painted() {
    for (motion, chronic) in [(Motion::Share(-0.3), false), (Motion::Graded, true)] {
        let f = function(motion, Some((0.4, 0.4)));
        let b = Beating::new(&f, (24.0, 9.0), Some(region(chronic)), 0.5).unwrap();
        assert!((b.ejection_fraction() - 0.4).abs() < 1e-9);
        for beat in [0.0, 0.5, 1.0] {
            let v = b.at(beat);
            for outer in [false, true] {
                let (want, got) = (counted(&v, outer), v.volume(outer));
                assert!((want / got - 1.0).abs() < 2e-3, "{want} {got}");
            }
        }
    }
}

#[test]
fn a_healthy_wall_keeps_its_volume_to_the_last_digits() {
    let b = Beating::new(&function(Motion::Graded, None), (24.0, 9.0), None, 0.0).unwrap();
    let muscle = |beat: f64| b.at(beat).volume(true) - b.at(beat).volume(false);
    for beat in [0.3, 1.0, 1.4] {
        assert!((muscle(beat) / muscle(0.0) - 1.0).abs() < 1e-9);
    }
}

#[test]
fn a_region_keeps_its_motion_at_every_height() {
    for (part, chronic) in [(0.0, false), (0.0, true), (-0.25, false), (1.0, false)] {
        let f = function(Motion::Share(part), None);
        let b = Beating::new(&f, (24.0, 9.0), Some(region(chronic)), 0.0).unwrap();
        let (rest, now) = (b.at(0.0), b.at(1.0));
        let reach = rest.region.unwrap().reach[0];
        for z in [0.0, 0.5 * reach, reach] {
            let radius = |v: &Ventricle, outer: bool| {
                let Con::Wall { square, .. } = v.solid([0.0; 3], z, outer) else {
                    panic!("not a wall")
                };
                square.iter().sum::<f64>().sqrt()
            };
            let ([i0, o0], [i1, o1]) = (
                [false, true].map(|o| radius(&rest, o)),
                [false, true].map(|o| radius(&now, o)),
            );
            let (moved, grown) = (i1 / i0 - 1.0, (o1 - i1) / (o0 - i0) - 1.0);
            match part {
                0.0 => assert!(
                    moved.abs() < 1e-9 && grown.abs() < 1e-9,
                    "{z} {moved} {grown}"
                ),
                1.0 => assert!(moved < -0.35 && grown > 0.3, "{z} {moved} {grown}"),
                _ => assert!(moved > 0.08 && grown < -0.05, "{z} {moved} {grown}"),
            }
        }
    }
}

#[test]
fn a_small_infarct_reaches_no_further_than_itself_and_its_border() {
    let small = Region {
        half: 0.39,
        depth: 0.505,
        ..region(true)
    };
    let f = Function {
        cavity: 1.0,
        wall: 1.0,
        ..function(Motion::Share(0.0), None)
    };
    let (rest, wall) = (24.0, 9.0);
    let at = |r: Region| Beating::new(&f, (rest, wall), Some(r), 0.0).unwrap();
    let reach = |b: &Beating| b.at(0.0).region.unwrap().reach;
    let ([low, _], [high, border]) = (reach(&at(small)), reach(&at(region(false))));
    assert!(low < 20.0 && high > 22.0 && high < 26.0, "{low} {high}");
    assert!((border - 25f64.to_radians() * 28.5).abs() < 1e-9);
    // Beyond it the wall is the healthy one.
    let health = Beating::new(&f, (rest, wall), None, 0.0).unwrap();
    let z = low + border + 0.1;
    for outer in [false, true] {
        let (a, b) = (at(small).at(1.0), health.at(1.0));
        assert!((a.area(z, outer) - b.area(z, outer)).abs() < 1e-9);
    }
    assert!(at(small).ejection_fraction() > at(region(true)).ejection_fraction() + 0.04);
}
