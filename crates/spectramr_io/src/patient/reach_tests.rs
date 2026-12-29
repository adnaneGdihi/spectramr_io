//! A scene drawn from the rows near a line against the whole scene.

use super::super::shape::{ANY, Con, turn};
use super::*;

/// A scene of 66 small solids of every kind, spread over 160 mm of z.
fn crowd() -> Scene {
    let mut scene = Scene::default();
    for i in 0..66u8 {
        let f = f64::from(i);
        let c = [
            30.0 * (1.7 * f).sin(),
            30.0 * (2.3 * f).cos(),
            80.0 * (0.9 * f).sin(),
        ];
        let a = [16.0, 11.0, 6.0 + f % 7.0];
        let q = turn([1.0, f.sin(), 0.3], 0.4 * f);
        let far = [c[0] + 20.0, c[1], c[2] + 15.0 * (3.1 * f).cos()];
        let fold = |depth| (depth, 8.0, f, 2.0);
        let con = match i % 11 {
            0 => Con::In { c, a, rot: f },
            1 => Con::Turned {
                c,
                a,
                q,
                within: true,
            },
            2 => Con::Rod {
                from: c,
                to: far,
                radii: [4.0, 9.0],
            },
            3 | 4 => {
                let (depth, count, phase, sharp) = fold(if i % 22 < 11 { 0.3 } else { -0.2 });
                Con::Folded {
                    c,
                    a,
                    depth,
                    count,
                    phase,
                    sharp,
                }
            }
            5 => {
                let (depth, count, phase, sharp) = fold(0.3);
                Con::Gyri {
                    c,
                    a,
                    depth,
                    count,
                    phase,
                    sharp,
                }
            }
            6 => Con::Wall {
                c,
                az: a[2],
                square: [90.0, 40.0, 0.0],
                window: [0.3, 0.5, 0.4],
            },
            7 => Con::Loft {
                c,
                a: [12.0, 9.0],
                along: [0.4, 0.1, 0.2, 0.0],
                power: 2.5,
            },
            8 => Con::Out { c, a, rot: 0.2 },
            9 => Con::Cleft {
                c,
                a: [16.0, 14.0, a[2]],
                waves: 6.0,
                phase: f,
                half: 0.8,
                depth: 7.0,
            },
            _ => Con::Half {
                nx: 0.6,
                ny: 0.8,
                d: c[0],
            },
        };
        let floor = Con::Plane {
            n: [0.0, 0.0, -1.0],
            d: 12.0 - c[2],
        };
        let roof = Con::Plane {
            n: [0.0, 0.1, 1.0],
            d: c[2] + 9.0,
        };
        scene.paint(1 + i % 40, ANY, vec![con, floor, roof]);
    }
    scene
}

#[test]
fn the_rows_of_a_line_draw_what_all_rows_draw() {
    let all = crowd();
    let (mut kept, mut lines) = (0, 0);
    for j in -45..=45 {
        let z = 2.0 * f64::from(j) + 0.37;
        let near = slice(all.clone(), z);
        assert!(near.rows.len() < all.rows.len());
        let mut on = Lines::new(&near, z);
        for i in 0..45 {
            let y = 2.0 * f64::from(i) - 44.3;
            let line = on.at(y);
            kept += line.rows.len();
            lines += all.rows.len();
            for x in (0..45).map(|i| 2.0 * f64::from(i) - 44.1) {
                assert_eq!(line.eval([x, y, z]), all.eval([x, y, z]), "{x} {y} {z}");
            }
        }
    }
    assert!(4 * kept < lines, "{kept} of {lines}");
}

#[test]
fn a_warped_scene_keeps_every_row() {
    let mut scene = crowd();
    scene.warp.amp = 3.0;
    let rows = scene.rows.len();
    assert_eq!(slice(scene, 500.0).rows.len(), rows);
}
