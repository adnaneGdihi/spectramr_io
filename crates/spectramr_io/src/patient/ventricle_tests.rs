//! The closed forms of the ventricle against sums over its angle and height.

use super::*;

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
    }
}

/// The volume in ml summed over small steps of the angle and the height, from the same primitive
/// the renderer paints.
fn counted(v: &Ventricle, outer: bool) -> f64 {
    let (n, m) = (720, 400);
    let end = v.half_lengths[usize::from(outer)];
    let mut sum = 0.0;
    for j in 0..m {
        let dz = ((j as f64 + 0.5) / m as f64 * 2.0 - 1.0) * end;
        let Con::Wall { square, .. } = v.solid([0.0; 3], dz, outer) else {
            panic!("not a wall")
        };
        for i in 0..n {
            let angle = (i as f64 + 0.5) / n as f64 * 2.0 * PI;
            let off = (angle - v.window[0]).rem_euclid(2.0 * PI);
            let w = window(off.min(2.0 * PI - off), v.window[1], v.window[2]);
            let r2 = (square[0] + w * (square[1] + w * square[2])) * (1.0 - (dz / end).powi(2));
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
