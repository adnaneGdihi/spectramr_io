//! The wall of an abdomen: an outline with a waist, ribs that run down and forward to the costal margin, the
//! sternum, the lungs above a domed diaphragm and the heart on it.

use super::{P, above, below, bone, rod};
use crate::patient::body::*;
use crate::patient::shape::{ANY, Con, Scene, mask};
use crate::patient::tissue::*;

/// The section of a body: its size, the thickness of its fat, how far the belly is lifted, all but the first in mm.
#[derive(Clone, Copy)]
pub struct Build {
    pub size: f64,
    pub fat: f64,
    pub lift: f64,
    /// Whether a thorax goes on above, which has the ribs, the lungs and the diaphragm.
    pub joined: bool,
}

/// The height at which a thorax goes on a joined abdomen, below its last rib.
pub const JOINT: f64 = 38.0;
/// Where the abdomen, drawn at the joint itself too, holds its organs only.
pub const ABOVE_JOINT: f64 = 38.01;

/// Height of the waist.
const WAIST: f64 = -60.0;
/// How the width and the depth change with the height above the waist.
const ALONG: [f64; 4] = [-0.052, 0.048, -0.03, 0.03];
/// Thickness of the wall between its fat and the cavity, and of the ribs in it.
const WALL: f64 = 11.0;

impl Build {
    /// The body `d` mm inside its skin.
    pub fn shell(&self, d: f64) -> Con {
        Con::Loft {
            c: [0.0, -self.lift / 2.0, WAIST],
            a: [
                150.0 * self.size + self.fat - d,
                97.0 * self.size + self.fat + self.lift / 2.0 - d,
            ],
            along: ALONG,
            power: 2.3,
        }
    }

    /// The cage of the ribs, `d` mm inside its surface; it leaves room for the muscles of the back.
    fn cage(&self, d: f64) -> Con {
        Con::Loft {
            c: [0.0, -9.0 * self.size - self.lift / 2.0, WAIST],
            a: [
                148.0 * self.size - d,
                84.0 * self.size + self.lift / 2.0 - d,
            ],
            along: ALONG,
            power: 2.6,
        }
    }

    /// The inside of the rib cage of a joined thorax at the joint, wider than the cavity at the reference slice.
    fn margin(&self) -> Con {
        Con::Loft {
            c: [0.0, -9.0 * self.size - self.lift / 2.0, ABOVE_JOINT],
            a: [133.0 * self.size, 77.0 * self.size + self.lift / 2.0],
            along: [-0.35, 0.0, -0.35, 0.0],
            power: 2.0,
        }
    }

    /// What lies inside the wall.
    pub fn cavity(&self) -> Con {
        self.cage(WALL)
    }
}

/// Height of a rib at the spine and how far to the front its bone goes, from the third to the twelfth.
const RIBS: [(f64, f64); 10] = [
    (290.0, -70.0),
    (262.0, -70.0),
    (234.0, -70.0),
    (206.0, -70.0),
    (178.0, -68.0),
    (150.0, -58.0),
    (123.0, -43.0),
    (95.0, -28.0),
    (66.0, 5.0),
    (34.0, 45.0),
];
/// Fall of a rib per mm to the front, and half of its height.
const FALL: f64 = 1.15;
const RIB: f64 = 7.0;
/// The costal cartilages: their height above the front of the cage and how they fall to the side.
const CARTILAGES: [(f64, f64); 4] = [(70.0, 0.6), (102.0, 0.5), (130.0, 0.5), (156.0, 0.48)];

/// Fat, muscle, ribs and the cavity, which is left filled with fat.
pub fn draw(scene: &mut Scene, b: &Build) {
    scene.paint(FAT, ANY, vec![b.shell(0.0)]);
    scene.paint(MUSCLE, mask(&[FAT]), vec![b.shell(b.fat)]);
    if b.joined {
        scene.paint(FAT, mask(&[MUSCLE]), vec![b.cavity()]);
        // It narrows to the rib cage of the thorax, above the reference slice.
        let margin = above(0.0);
        scene.paint(MUSCLE, mask(&[FAT]), vec![b.cavity(), margin]);
        scene.paint(FAT, mask(&[MUSCLE]), vec![b.cavity(), margin, b.margin()]);
    } else {
        ribs(scene, b);
    }
}

/// The ribs, their cartilages, the sternum, and the cavity inside them.
fn ribs(scene: &mut Scene, b: &Build) {
    let s = b.size;
    let wall = mask(&[MUSCLE]);
    for (z, front) in RIBS {
        // Between two planes that fall to the front, in the wall only.
        bone(scene, wall, 1.8, |d| {
            let at = z - FALL * 66.0 * s;
            let edge = |up: f64| Con::Plane {
                n: [0.0, -up * FALL, up],
                d: up * at + RIB - 1.5 * d,
            };
            let front = Con::Half {
                nx: 0.0,
                ny: -1.0,
                d: -front * s,
            };
            vec![b.cage(1.0 + d), edge(1.0), edge(-1.0), front]
        });
    }
    for (z, fall) in CARTILAGES {
        for side in [-1.0, 1.0] {
            let edge = |up: f64| Con::Plane {
                n: [up * side * fall, 0.0, up],
                d: up * z + 5.5,
            };
            let own = Con::Half {
                nx: -side,
                ny: 0.45,
                d: -22.0,
            };
            let cons = vec![b.cage(1.5), edge(1.0), edge(-1.0), own, anterior(-12.0 * s)];
            scene.paint(CARTILAGE, wall, cons);
        }
    }
    // The inner table of the ribs, then the lining of the cavity.
    scene.paint(BONE, mask(&[MARROW]), vec![b.cage(WALL - 3.0)]);
    let ribs = mask(&[MUSCLE, BONE, CARTILAGE]);
    scene.paint(MUSCLE, ribs, vec![b.cage(WALL - 1.5)]);
    scene.paint(FAT, mask(&[MUSCLE]), vec![b.cavity()]);
    let chest = mask(&[MUSCLE, CARTILAGE]);
    bone(scene, chest, 1.5, |d| {
        let plate = column(0.0, -88.0 * s - b.lift, 18.0 - d, 6.5 - d);
        vec![plate, above(70.0 + d)]
    });
    let tip = column(0.0, -87.0 * s - b.lift, 8.0, 4.0);
    scene.paint(CARTILAGE, chest, vec![tip, above(48.0), below(70.0)]);
}

/// The half-ellipsoids under the two sides of the diaphragm, `d` mm below its surface.
pub fn domes(b: &Build, breath: &Breath, d: f64) -> [Con; 2] {
    let s = b.size;
    let right = breath.carry([-66.0 * s, -8.0 * s, 10.0], 1.0);
    let left = breath.carry([64.0 * s, -4.0 * s, 10.0], 1.0);
    [
        solid(right, [88.0 * s - d, 78.0 * s - d, 98.0 - d]),
        solid(left, [84.0 * s - d, 76.0 * s - d, 88.0 - d]),
    ]
}

/// The lungs in what the diaphragm leaves of the chest, the mediastinum and the lower part of the heart.
pub fn chest(scene: &mut Scene, b: &Build, breath: &Breath) {
    let s = b.size;
    let cavity = b.cavity();
    let low = breath.carry([0.0, 0.0, 10.0], 1.0)[2];
    scene.paint(LUNG, mask(&[FAT]), vec![cavity, above(low)]);
    for (muscle, under) in domes(b, breath, 0.0).into_iter().zip(domes(b, breath, 3.0)) {
        scene.paint(MUSCLE, mask(&[LUNG]), vec![cavity, muscle]);
        scene.paint(FAT, mask(&[LUNG, MUSCLE]), vec![cavity, under]);
    }
    let air = mask(&[LUNG]);
    let middle: P = breath.carry([4.0 * s, 26.0 * s, 160.0], 0.5);
    scene.paint(FAT, air, vec![solid(middle, [34.0 * s, 32.0 * s, 110.0])]);
    let heart = breath.carry([22.0 * s, -34.0 * s, 128.0], 0.8);
    scene.paint(FAT, air, vec![cavity, solid(heart, [68.0, 47.0, 54.0])]);
    let sac = mask(&[FAT, LUNG]);
    let above_dome = above(low + 55.0);
    scene.paint(
        MYOCARDIUM,
        sac,
        vec![solid(heart, [62.0, 41.0, 47.0]), above_dome],
    );
    let [x, y, z] = heart;
    let left = rod(
        [x + 30.0, y - 6.0, z - 18.0],
        [x + 8.0, y + 12.0, z + 30.0],
        [14.0, 21.0],
    );
    let right = rod(
        [x - 6.0, y - 24.0, z - 24.0],
        [x - 34.0, y + 4.0, z + 20.0],
        [13.0, 21.0],
    );
    for room in [left, right] {
        scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![room]);
    }
}
