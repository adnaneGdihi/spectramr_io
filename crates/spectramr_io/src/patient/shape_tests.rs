//! The solids that turn, taper or change along z against their closed forms, and the set of painted tissues.

use super::*;
use std::f64::consts::PI;

/// The volume where `con` holds, mm^3, from cells of `step` mm in a cube of half-side `half`.
fn volume(con: &Con, half: f64, step: f64) -> f64 {
    let k = con.encode();
    let n = (2.0 * half / step) as usize;
    let at = |i: usize| -half + (i as f64 + 0.5) * step;
    let mut held = 0usize;
    for i in 0..n * n * n {
        held += usize::from(holds(&k, [at(i % n), at(i / n % n), at(i / n / n)]));
    }
    held as f64 * step.powi(3)
}

fn close(got: f64, want: f64) {
    assert!((got / want - 1.0).abs() < 0.01, "{got} against {want}");
}

#[test]
fn a_turned_ellipsoid_keeps_its_volume_and_points_where_it_was_turned() {
    // A quarter turn about y takes the long axis z to x.
    let q = turn([0.0, 1.0, 0.0], PI / 2.0);
    let (c, a) = ([1.0, -2.0, 3.0], [3.0, 5.0, 12.0]);
    let k = Con::Turned {
        c,
        a,
        q,
        within: true,
    };
    let e = k.encode();
    assert!(holds(&e, [12.5, -2.0, 3.0]) && !holds(&e, [1.0, -2.0, 7.0]));
    close(volume(&k, 16.0, 0.4), 4.0 / 3.0 * PI * 3.0 * 5.0 * 12.0);
    let out = Con::Turned {
        c,
        a,
        q,
        within: false,
    }
    .encode();
    assert!(!holds(&out, [12.5, -2.0, 3.0]) && holds(&out, [1.0, -2.0, 7.0]));
    // About z it is the ellipsoid that turns in plane.
    let flat = Con::In { c, a, rot: 0.7 }.encode();
    let same = Con::Turned {
        c,
        a,
        q: turn([0.0, 0.0, 1.0], 0.7),
        within: true,
    }
    .encode();
    for i in 0..4000 {
        let p = [
            (i % 20) as f64 - 9.7,
            (i / 20 % 20) as f64 - 9.6,
            (i / 400) as f64 - 4.5,
        ];
        assert_eq!(holds(&flat, p), holds(&same, p), "{p:?}");
    }
}

#[test]
fn a_rod_is_a_cylinder_with_round_ends_that_may_taper() {
    let rod = |r0, r1| Con::Rod {
        from: [-4.0, -4.0, -4.0],
        to: [3.7, 4.4, 2.9],
        radii: [r0, r1],
    };
    let long = (7.7f64.powi(2) + 8.4f64.powi(2) + 6.9f64.powi(2)).sqrt();
    close(
        volume(&rod(3.0, 3.0), 8.0, 0.2),
        PI * 9.0 * long + 4.0 / 3.0 * PI * 27.0,
    );
    // Between the ends the section shrinks evenly; each end is half a ball.
    let cone = PI * long * (16.0 + 4.0 + 1.0) / 3.0;
    close(
        volume(&rod(4.0, 1.0), 9.0, 0.2),
        cone + 2.0 / 3.0 * PI * (64.0 + 1.0),
    );
    let ball = Con::Rod {
        from: [0.0; 3],
        to: [0.0; 3],
        radii: [2.0, 5.0],
    };
    close(volume(&ball, 4.0, 0.1), 4.0 / 3.0 * PI * 8.0);
}

#[test]
fn a_loft_has_the_section_that_its_height_gives() {
    let k = Con::Loft {
        c: [0.0, 0.0, 0.0],
        a: [10.0, 6.0],
        along: [1.0, -2.0, -1.0, 0.0],
        power: 2.0,
    };
    let e = k.encode();
    // 50 mm up: 10 (1 + 0.5 - 0.5) and 6 (1 - 0.5).
    assert!(holds(&e, [9.99, 0.0, 50.0]) && !holds(&e, [10.01, 0.0, 50.0]));
    assert!(holds(&e, [0.0, 2.99, 50.0]) && !holds(&e, [0.0, 3.01, 50.0]));
    // A semi-axis that has shrunk to nothing ends the solid.
    assert!(!holds(&e, [0.0, 0.0, 101.0]));
    let square = Con::Loft {
        c: [0.0; 3],
        a: [5.0, 5.0],
        along: [0.0; 4],
        power: 4.0,
    };
    // The area of |x|^4 + |y|^4 <= 1 is 3.7081.
    close(volume(&square, 6.0, 0.1), 3.7081 * 25.0 * 12.0);
}

#[test]
fn a_plane_cuts_in_any_direction() {
    let k = Con::Plane {
        n: [0.0, 0.6, 0.8],
        d: 1.0,
    }
    .encode();
    assert!(holds(&k, [50.0, 0.0, 1.24]) && !holds(&k, [50.0, 0.0, 1.26]));
}

#[test]
fn a_row_holds_every_tissue_of_its_set() {
    let last = N_TISSUE as u8 - 1;
    let mut scene = Scene::default();
    scene.paint(last, ANY, vec![]);
    scene.paint(1, mask(&[last, 2]), vec![]);
    assert_eq!(scene.eval([0.0; 3]).0, 1);
    let rows = scene.rows.as_chunks::<ROW>().0;
    assert_eq!(painted_over(&rows[0]), u64::MAX);
    assert_eq!(painted_over(&rows[1]), 1 << last | 1 << 2);
}

#[test]
fn tissue_is_carried_to_where_it_is_found_again() {
    let warp = Warp {
        centre: [60.0, 10.0, 0.0],
        radius: 18.0,
        amp: 6.0,
        width: 90.0,
    };
    for p in [[0.0, 0.0, 0.0], [30.0, -20.0, 5.0], [-40.0, 50.0, 0.0]] {
        let now = warp.carried(p);
        let back = warp.source(now);
        assert!((0..3).all(|i| (back[i] - p[i]).abs() < 1e-9), "{back:?}");
    }
    assert!(warp.carried([0.0, 10.0, 0.0])[0] < -0.5);
}
