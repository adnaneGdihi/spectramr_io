//! The wall of a chest: skin and muscle, twelve pairs of ribs as oblique rings with their cartilages, the sternum, the
//! scapulae and collar bones, and the thoracic spine with its discs and cord. Every shape and size is an assumption.

use super::body::*;
use super::organs::{ANNULUS, CORD_GREY, CORD_WHITE, VERTEBRAL};
use super::shape::{ANY, Con, Scene, frame, mask};
use super::tissue::*;

/// Half-widths of the inside of the rib cage at the reference height, and how it narrows upwards.
const CAGE: [f64; 2] = [132.0, 88.0];
const NARROWS: [f64; 4] = [-0.10, -0.14, -0.05, -0.08];
/// Those of the muscles outside it, which go on into the shoulders.
const BODY_AXES: [f64; 2] = [152.0, 108.0];
const BODY_NARROWS: [f64; 4] = [-0.02, -0.06, -0.04, -0.12];
/// Both in a body: as wide at the neck, and at the costal margin as wide as the abdomen.
const JOINED_NARROWS: [f64; 4] = [-0.156, -0.103, -0.086, -0.056];
const JOINED_BODY: [f64; 4] = [-0.055, -0.036, -0.111, -0.073];
/// The back beside the spine is straight, where the trunk narrows: middle and half-widths. Else the skin would cut the spine.
const BACK: ([f64; 2], [f64; 2]) = ([0.0, 56.0], [80.0, 52.0]);
/// Thickness and half-height of a rib, its cortex, the distance between two and the height of the first at the spine, mm.
const RIB: [f64; 2] = [8.0, 6.0];
const CORTEX_MM: f64 = 1.2;
pub(super) const PITCH: f64 = 23.0;
const FIRST: f64 = 135.0;
/// Fall of a rib from the spine to the front, mm per mm.
const FALL: f64 = 0.38;
/// Middle of the vertebral bodies from the middle of the chest.
pub(super) const SPINE_Y: f64 = 70.0;

/// `z <= high`, and `z >= low`.
pub(super) fn below(high: f64) -> Con {
    Con::Plane {
        n: [0.0, 0.0, 1.0],
        d: high,
    }
}

pub(super) fn above(low: f64) -> Con {
    Con::Plane {
        n: [0.0, 0.0, -1.0],
        d: -low,
    }
}

/// Where a chest is drawn: its `size` in plane and how far the front has come forward with the breath.
#[derive(Clone, Copy)]
pub(super) struct Wall {
    pub size: f64,
    pub lift: f64,
    pub fat: f64,
    /// Whether an abdomen goes on below.
    pub joined: bool,
}

impl Wall {
    fn loft(&self, a: [f64; 2], along: [f64; 4], d: f64) -> Con {
        Con::Loft {
            c: [0.0, -0.5 * self.lift, 0.0],
            a: [a[0] * self.size + d, a[1] * self.size + d + 0.5 * self.lift],
            along,
            power: 2.0,
        }
    }

    /// The inside of the rib cage, `d` mm wider.
    pub fn cage(&self, d: f64) -> Con {
        let along = if self.joined { JOINED_NARROWS } else { NARROWS };
        self.loft(CAGE, along, d)
    }

    /// The surface of the muscles, `d` mm further out.
    fn body(&self, d: f64) -> Con {
        let along = if self.joined {
            JOINED_BODY
        } else {
            BODY_NARROWS
        };
        self.loft(BODY_AXES, along, d)
    }

    pub fn at(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        [x * self.size, y * self.size, z]
    }

    /// Skin, muscle and bones; the cavity is left filled with fat.
    pub fn draw(&self, scene: &mut Scene) {
        scene.paint(FAT, ANY, vec![self.body(self.fat)]);
        let muscle = self.body(0.0);
        let back = |d: f64| {
            let ([x, y], [a, b]) = BACK;
            column(x, y * self.size, a * self.size + d, b * self.size + d)
        };
        scene.paint(FAT, ANY, vec![back(self.fat)]);
        scene.paint(MUSCLE, mask(&[FAT]), vec![muscle]);
        scene.paint(MUSCLE, mask(&[FAT]), vec![back(0.0)]);
        let soft = mask(&[MUSCLE]);
        for s in [-1.0, 1.0] {
            // Fat of the armpit, the layer between the muscles of the back, and the shoulder blade.
            let pit = solid(self.at(s * 104.0, -8.0, 92.0), [16.0, 34.0, 44.0]);
            scene.paint(FAT, soft, vec![muscle, pit]);
            self.scapula(scene, s);
        }
        self.ribs(scene);
        let wall = mask(&[MUSCLE, FAT, BONE, MARROW, CARTILAGE]);
        scene.paint(FAT, wall, vec![self.cage(0.0)]);
        for s in [-1.0, 1.0] {
            let [from, to] = [
                self.at(s * 12.0, -76.0, 112.0),
                self.at(s * 118.0, -8.0, 136.0),
            ];
            let bone = |r: f64| Con::Rod {
                from,
                to,
                radii: [r; 2],
            };
            scene.paint(BONE, wall, vec![bone(6.0)]);
            scene.paint(MARROW, mask(&[BONE]), vec![bone(6.0 - CORTEX_MM)]);
        }
    }

    fn scapula(&self, scene: &mut Scene, s: f64) {
        // Its plane follows the rib cage: 35 degrees from the frontal one.
        let (sn, cs) = 35.0f64.to_radians().sin_cos();
        let q = frame([s * sn, cs, 0.0], [-s * cs, sn, 0.0]);
        let c = self.at(s * 88.0, 71.0, 72.0);
        let blade = |d: f64| Con::Turned {
            c,
            a: [4.5 - d, 42.0 - d, 66.0 - d],
            q,
            within: true,
        };
        scene.paint(BONE, mask(&[MUSCLE]), vec![blade(0.0)]);
        scene.paint(MARROW, mask(&[BONE]), vec![blade(1.5)]);
        // Its spine, out to the shoulder.
        let rod = |r: f64| Con::Rod {
            from: self.at(s * 62.0, 92.0, 100.0),
            to: self.at(s * 122.0, 34.0, 134.0),
            radii: [0.6 * r, r],
        };
        let over = mask(&[MUSCLE, FAT, BONE, MARROW]);
        scene.paint(BONE, over, vec![rod(6.0)]);
        scene.paint(MARROW, mask(&[BONE]), vec![rod(4.5)]);
    }

    /// The ribs are cut out of the shell of the cage by pairs of oblique planes.
    fn ribs(&self, scene: &mut Scene) {
        let norm = FALL.hypot(1.0);
        let back = CAGE[1] * self.size;
        let slab = |k: usize, half: f64| {
            let middle = FIRST - PITCH * k as f64 - FALL * back;
            [1.0, -1.0].map(|s: f64| Con::Plane {
                n: [0.0, -s * FALL / norm, s / norm],
                d: s * middle / norm + half,
            })
        };
        // The last two end in the flank.
        let ends = |k: usize, mut cons: Vec<Con>| {
            if k >= 10 {
                cons.push(Con::Half {
                    nx: 0.0,
                    ny: -1.0,
                    d: if k == 10 { 20.0 } else { -20.0 },
                });
            }
            cons
        };
        let soft = mask(&[MUSCLE, FAT]);
        for k in 0..12 {
            let [p, q] = slab(k, RIB[1]);
            scene.paint(BONE, soft, ends(k, vec![self.cage(RIB[0]), p, q]));
            let [p, q] = slab(k, RIB[1] - CORTEX_MM);
            let core = vec![self.cage(RIB[0] - CORTEX_MM), p, q];
            scene.paint(MARROW, mask(&[BONE]), ends(k, core));
        }
        // The front of the ribs is cartilage, and below the sternum there is none.
        let bony = mask(&[BONE, MARROW]);
        let front = anterior(-0.72 * CAGE[1] * self.size);
        scene.paint(CARTILAGE, bony, vec![self.cage(RIB[0]), front]);
        let arch = solid(self.at(0.0, -104.0, -124.0), [92.0, 66.0, 76.0]);
        let gone = bony | mask(&[CARTILAGE]);
        scene.paint(MUSCLE, gone, vec![self.cage(RIB[0] + 0.1), arch]);
        let half = |s: f64, x: f64| Con::Half {
            nx: s,
            ny: 0.0,
            d: x,
        };
        let wide = |d: f64| {
            vec![
                self.cage(RIB[0] + 2.0 - d),
                half(1.0, 17.0 - d),
                half(-1.0, 17.0 - d),
                solid(self.at(0.0, -90.0, 28.0), [60.0, 40.0, 78.0 - d]),
            ]
        };
        scene.paint(BONE, gone | soft, wide(0.0));
        scene.paint(MARROW, mask(&[BONE]), wide(CORTEX_MM));
        let inner = vec![self.cage(CORTEX_MM)];
        scene.paint(BONE, mask(&[MARROW]), inner);
    }

    /// The spine, painted over the lungs.
    pub fn spine(&self, scene: &mut Scene) {
        let y = SPINE_Y * self.size;
        let near = mask(&[FAT, LUNG, MUSCLE, BONE, MARROW]);
        let beside = Con::In {
            c: [0.0, y + 30.0, 0.0],
            a: [46.0, 19.0, 1e6],
            rot: 0.0,
        };
        scene.paint(MUSCLE, near, vec![beside]);
        for k in 0..13 {
            // Spinous processes, that point to the feet.
            let z = FIRST + 8.0 - PITCH * k as f64;
            let rod = |r: f64| Con::Rod {
                from: [0.0, y + 26.0, z],
                to: [0.0, y + 45.0, z - 22.0],
                radii: [r, r],
            };
            scene.paint(BONE, near, vec![rod(3.5)]);
            // The transverse processes of both sides, through the arch.
            let across = |x: f64| [x, y + 21.0, z - 4.0];
            let wings = Con::Rod {
                from: across(-32.0),
                to: across(32.0),
                radii: [4.0; 2],
            };
            scene.paint(BONE, near, vec![wings]);
        }
        let ring = |a: f64, b: f64| column(0.0, y + 21.0, a, b);
        scene.paint(BONE, near, vec![ring(13.0, 11.0)]);
        cased(
            scene,
            near,
            VERTEBRAL,
            [0.0, y, 0.0],
            [17.0 * self.size, 14.5, 1e6],
            CORTEX_MM,
            0.0,
        );
        let bony = mask(&[BONE, VERTEBRAL]);
        for k in 0..14 {
            let z = FIRST + 0.5 * PITCH - PITCH * k as f64;
            let disc = column(0.0, y, 17.0 * self.size, 14.5);
            scene.paint(ANNULUS, bony, vec![disc, above(z - 2.5), below(z + 2.5)]);
        }
        let all = bony | mask(&[ANNULUS]);
        scene.paint(CSF, all, vec![ring(9.0, 7.5)]);
        scene.paint(CORD_WHITE, mask(&[CSF]), vec![ring(4.6, 3.6)]);
        scene.paint(CORD_GREY, mask(&[CORD_WHITE]), vec![ring(2.2, 1.0)]);
    }
}
