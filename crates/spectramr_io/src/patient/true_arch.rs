//! What lies behind and beside the bodies of `true_spine`: the nerves in their foramina, the arches and the ligaments
//! between them.

use super::body::cased;
use super::lumbar::{Place, Sizes};
use super::organs::{CORD_WHITE, VERTEBRAL};
use super::shape::{Con, Scene, mask};
use super::structure::LIGAMENT;
use super::tissue::*;
use super::true_spine::S1;

/// The nerve that leaves under each pedicle, in the fat of its foramen.
pub(super) fn nerves(scene: &mut Scene, s: &Sizes, bodies: &[Place], back: f64) {
    let half = 0.5 * s.body;
    for p in &bodies[1..S1] {
        for side in [-1.0, 1.0] {
            let fat = p.solid(back - 1.0, half - 1.0, side * 16.0, [6.0, 9.0, 9.0]);
            scene.paint(FAT, mask(&[MUSCLE]), vec![fat]);
            let point = |along: f64, down: f64, z: f64| {
                let [x, y] = p.step(back + along, down);
                [x, y, side * z]
            };
            let nerve = Con::Rod {
                from: point(-1.0, 2.0, s.canal - 1.0),
                to: point(-2.0, half + 1.0, 24.0),
                radii: [1.6, 2.6],
            };
            scene.paint(CORD_WHITE, mask(&[FAT, MUSCLE]), vec![nerve]);
        }
    }
}

/// Pedicles, laminae, joints and the spinous process, with the ligaments between those of two bodies.
pub(super) fn arch(scene: &mut Scene, s: &Sizes, p: &Place, back: f64, i: usize) {
    let soft = mask(&[FAT, MUSCLE]);
    let behind = back + s.canal + 3.0;
    let half = 0.5 * (s.body + s.disc);
    for side in [-1.0, 1.0] {
        let yellow = p.solid(behind - 0.5, half, side * 4.5, [1.8, 0.45 * s.body, 5.0]);
        scene.paint(LIGAMENT, soft, vec![yellow]);
        let parts = [
            (s.depth + 4.0, -5.0, 14.5, [9.0, 6.5, 4.5]),
            (behind + 1.5, 6.0, 6.5, [3.4, 9.0, 6.0]),
            (behind + 1.0, half - 1.0, 15.5, [7.0, 11.0, 5.0]),
        ];
        for (along, down, z, semi) in parts {
            let [x, y] = p.step(along, down);
            cased(scene, soft, VERTEBRAL, [x, y, side * z], semi, 1.2, p.rot);
        }
    }
    let [x, y] = p.step(behind + 15.0, 9.0);
    cased(
        scene,
        soft,
        VERTEBRAL,
        [x, y, 0.0],
        [15.0, 9.0, 3.6],
        1.2,
        p.rot - 0.12,
    );
    if i + 1 < S1 {
        let between = p.solid(behind + 14.0, 9.0 + half, 0.0, [12.0, 4.5, 1.4]);
        scene.paint(LIGAMENT, soft, vec![between]);
    }
    let [up, down] = p.slab(half + 3.0);
    let tip = p.solid(behind + 31.0, 0.0, 0.0, [1.4, 1e6, 5.0]);
    scene.paint(LIGAMENT, soft, vec![tip, up, down]);
}
