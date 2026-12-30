//! A lumbar spine with the lowest thoracic vertebrae: bodies, discs, arches and processes, the canal and the muscles
//! along it.

use super::{P, above, below, rod};
use crate::patient::body::*;
use crate::patient::organs::{ANNULUS, NUCLEUS, VERTEBRAL};
use crate::patient::shape::{Con, Scene, mask};
use crate::patient::tissue::*;

/// Heights of the discs from T8/T9 to L4/L5, and the pitch above the last.
const DISCS: [f64; 10] = [
    162.0, 136.0, 109.0, 80.0, 50.0, 17.0, -18.0, -54.0, -90.0, -126.0,
];
/// Half of the height of a disc.
const DISC: f64 = 4.6;

/// The spine about the middle of its bodies at the depth `y`, seen by the heights `z + up`.
pub fn draw(scene: &mut Scene, size: f64, y: f64) {
    let over = mask(&[FAT, LUNG, MUSCLE, BONE, MARROW]);
    // The erector muscles on both sides of the processes.
    for x in [-26.0, 26.0] {
        let back = column(x * size, y + 38.0 * size, 25.0 * size, 14.0 * size);
        scene.paint(MUSCLE, over, vec![back]);
    }
    let body = |d: f64| Con::Loft {
        c: [0.0, y, 0.0],
        a: [23.0 * size - d, 16.5 * size - d],
        along: [-0.06, 0.0, -0.04, 0.0],
        power: 2.4,
    };
    scene.paint(BONE, over, vec![body(0.0)]);
    scene.paint(VERTEBRAL, mask(&[BONE]), vec![body(1.3)]);
    let column_of = mask(&[BONE, VERTEBRAL]);
    for z in DISCS {
        let slab = |half: f64| [above(z - half), below(z + half)];
        let [a, b] = slab(DISC + 1.0);
        scene.paint(BONE, column_of, vec![body(0.0), a, b]);
        let [a, b] = slab(DISC);
        scene.paint(ANNULUS, mask(&[BONE]), vec![body(0.0), a, b]);
    }
    for z in DISCS {
        let c = [0.0, y + 1.5, z];
        let inner = solid(c, [14.0 * size, 9.5 * size, DISC - 0.8]);
        scene.paint(NUCLEUS, mask(&[ANNULUS]), vec![inner]);
    }
    // Arch, transverse and spinous process of each vertebra, then the canal through them.
    let near = over & !mask(&[BONE, MARROW]) | mask(&[FAT]);
    for pair in DISCS.windows(2) {
        let z = 0.5 * (pair[0] + pair[1]);
        let (back, side) = (y + 26.0 * size, 38.0 * size);
        let arch = solid([0.0, back, z], [15.0 * size, 11.0, 12.0]);
        scene.paint(BONE, near, vec![arch]);
        let from = [-side, back + 1.0, z + 2.0];
        let across = rod(from, [side, back + 1.0, z + 2.0], [3.6, 3.6]);
        scene.paint(BONE, near, vec![across]);
        let end = [0.0, y + 52.0 * size, z - 12.0];
        let spinous = rod([0.0, back + 6.0, z], end, [4.0, 4.5]);
        scene.paint(BONE, near, vec![spinous]);
    }
    let canal = [0.0, y + 24.0 * size];
    let inside = near | mask(&[BONE]);
    scene.paint(FAT, inside, vec![column(canal[0], canal[1], 9.5, 7.8)]);
    scene.paint(
        CSF,
        mask(&[FAT]),
        vec![column(canal[0], canal[1], 8.0, 6.6)],
    );
    let cord = vec![column(canal[0], canal[1], 4.8, 3.6), above(12.0)];
    scene.paint(crate::patient::organs::CORD_WHITE, mask(&[CSF]), cord);
}

/// How far behind the middle of a body whose size is 1 the middle of its vertebrae lies.
pub const DEPTH: f64 = 46.0;
/// Where the psoas of that body is widest, in the frame of its abdomen.
pub const PSOAS: P = [50.0, 32.0, -115.0];

/// Psoas and quadratus lumborum: the first widens downwards and goes to the front.
/// A `joined` abdomen leaves the rest of the psoas to its pelvis.
pub fn flanks(scene: &mut Scene, size: f64, y: f64, joined: bool) {
    let free = mask(&[FAT]);
    for side in [-1.0, 1.0] {
        let x = |v: f64| side * v * size;
        let low = [x(PSOAS[0]), y + (PSOAS[1] - DEPTH), PSOAS[2]];
        let runs = [
            ([x(28.0), y + 4.0, 22.0], low, [7.0, 22.0]),
            (low, [x(66.0), y - 34.0, -190.0], [22.0, 23.0]),
        ];
        for &(from, to, radii) in &runs[..if joined { 1 } else { 2 }] {
            scene.paint(MUSCLE, free, vec![rod(from, to, radii)]);
        }
        let square = column(x(64.0), y + 15.0, 24.0 * size, 8.0);
        scene.paint(MUSCLE, free, vec![square, above(-135.0), below(38.0)]);
    }
}
