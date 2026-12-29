//! The neck with the detail `true_shape`: vertebrae with discs, foramina, nerves and vertebral arteries, a windpipe that
//! becomes the larynx and the throat, and lobes of the thyroid that taper. It has the sizes and the vessels that the
//! plain neck of the seed has. All shapes are assumptions.

use super::body::*;
use super::detail::TRUE_SHAPE;
use super::draw::{Rec, Record, put};
use super::neck::{CORD_Y, Sizes, THROAT, VERTEBRA_Y};
use super::organs::*;
use super::shape::{Con, Scene, mask, turn};
use super::structure::LIGAMENT;
use super::tissue::*;

/// The distance of two vertebrae and half the height of a body, mm.
const PITCH: f64 = 17.5;
const BODY: f64 = 6.1;
/// The larynx: the top of the windpipe and the height of the vocal folds.
const CRICOID: f64 = 24.0;
const FOLDS: f64 = 38.0;

/// The part between two heights.
fn from_to(low: f64, high: f64) -> [Con; 2] {
    [(-1.0, -low), (1.0, high)].map(|(nz, d)| Con::Plane {
        n: [0.0, 0.0, nz],
        d,
    })
}

/// A column cut at two heights.
fn drum(c: [f64; 2], a: [f64; 2], [low, high]: [f64; 2]) -> Vec<Con> {
    let [l, h] = from_to(low, high);
    vec![column(c[0], c[1], a[0], a[1]), l, h]
}

/// The lobes, wide in their lower part, and the isthmus.
pub(super) fn gland(scene: &mut Scene, over: u64, s: &Sizes) {
    for side in [-1.0, 1.0] {
        let x = side * (s.airway + 8.0);
        let g = s.gland;
        let lobe = Con::Rod {
            from: [x, THROAT + 2.0, -13.0 * g],
            to: [x + side * 1.5, THROAT + 4.0, 21.0 * g],
            radii: [7.6 * g, 3.4 * g],
        };
        scene.paint(THYROID, over, vec![lobe]);
    }
    let isthmus = solid(
        [0.0, THROAT - s.airway - 3.0, -8.0],
        [12.0, 2.4 * s.gland, 7.0],
    );
    scene.paint(THYROID, over, vec![isthmus]);
    for side in [-1.0, 1.0] {
        let bridge = Con::Rod {
            from: [0.0, THROAT - s.airway - 3.0, -8.0],
            to: [side * (s.airway + 7.0), THROAT - 1.0, -8.0],
            radii: [2.4 * s.gland, 4.0 * s.gland],
        };
        scene.paint(THYROID, over, vec![bridge]);
    }
}

/// The windpipe with its open rings, the cricoid, the thyroid cartilage, the vocal folds and the throat above.
pub(super) fn airway(scene: &mut Scene, record: &mut Record, s: &Sizes) {
    let r = s.airway;
    let wall = mask(&[FAT, MUSCLE, THYROID]);
    let [low, high] = [[-1e5, CRICOID - 6.0], [CRICOID - 6.0, CRICOID + 6.0]];
    let pipe = |d: f64, z: [f64; 2]| drum([0.0, THROAT], [r + d, r + d], z);
    scene.paint(MUSCLE, wall, pipe(1.2, low));
    let mut rings = pipe(1.9, low);
    rings.push(anterior(THROAT + 0.55 * r));
    scene.paint(CARTILAGE, wall, rings);
    // The cricoid is a full ring, high at the back.
    scene.paint(CARTILAGE, wall, pipe(2.8, high));
    let larynx = drum(
        [0.0, THROAT - 1.0],
        [r + 7.0, r + 6.0],
        [CRICOID + 6.0, 62.0],
    );
    scene.paint(FAT, wall, larynx.clone());
    let inner = drum([0.0, THROAT], [r + 1.0, r + 3.0], [CRICOID + 6.0, 62.0]);
    scene.paint(MUSCLE, wall, inner);
    for side in [-1.0, 1.0] {
        // The two plates of the thyroid cartilage meet at the front.
        let plate = Con::Turned {
            c: [side * 11.5, THROAT - 5.0, FOLDS + 3.0],
            a: [1.7, 17.0, 14.0],
            q: turn([0.0, 0.0, 1.0], side * -0.62),
            within: true,
        };
        scene.paint(CARTILAGE, wall, vec![plate]);
        let horn = solid([side * 4.0, THROAT + 7.5, CRICOID + 9.0], [2.6, 3.0, 5.0]);
        scene.paint(CARTILAGE, mask(&[MUSCLE]), vec![horn]);
    }
    let bed = mask(&[MUSCLE, CARTILAGE, FAT]);
    scene.paint(GAS, bed, pipe(0.0, low));
    scene.paint(GAS, bed, pipe(-0.5, high));
    let mut hall =
        |c: [f64; 3], a: [f64; 3]| scene.paint(GAS, mask(&[MUSCLE, FAT]), vec![solid(c, a)]);
    hall([0.0, THROAT, CRICOID + 5.0], [r - 1.0, r, 7.0]);
    // The slit between the folds, wide at the back in quiet breathing.
    hall([0.0, THROAT + 1.0, FOLDS], [2.4, r, 6.0]);
    hall([0.0, THROAT, FOLDS + 12.0], [r - 1.0, r - 1.0, 10.0]);
    hall([0.0, THROAT + 9.0, FOLDS + 26.0], [15.0, 6.5, 18.0]);
    put(record, "vocal_folds_z_mm", Rec::F(FOLDS));
}

/// Seven vertebrae with their discs around a canal without steps, the arteries in them and the nerves between them.
pub(super) fn spine(scene: &mut Scene, record: &mut Record, s: &Sizes) {
    let soft = mask(&[FAT, MUSCLE]);
    let wide = 13.0 * s.size;
    let cord = [0.0, CORD_Y];
    scene.paint(FAT, soft, vec![column(0.0, CORD_Y, 14.0, 9.5)]);
    let front = |d: f64| vec![column(0.0, VERTEBRA_Y, wide + d, 9.0 + d)];
    scene.paint(LIGAMENT, soft, front(0.8));
    let inside = soft | mask(&[LIGAMENT]);
    scene.paint(ANNULUS, inside, front(0.2));
    let in_bone = mask(&[BONE]);
    for k in -4..=4 {
        let z = PITCH * f64::from(k);
        let cut =
            |half: f64, d: f64| drum([0.0, VERTEBRA_Y], [wide - d, 9.0 - d], [z - half, z + half]);
        scene.paint(BONE, mask(&[ANNULUS]), cut(BODY, 0.0));
        scene.paint(VERTEBRAL, in_bone, cut(BODY - 1.0, 1.0));
        let gap = z + 0.5 * PITCH;
        scene.paint(
            NUCLEUS,
            mask(&[ANNULUS]),
            vec![solid([0.0, VERTEBRA_Y + 0.5, gap], [0.5 * wide, 4.5, 2.2])],
        );
        // The arch behind the canal.
        let ring = |d: f64| drum(cord, [16.0 - d, 12.0 - d], [z - 7.0 + d, z + 3.0 - d]);
        let mut arch = ring(0.0);
        arch.push(outside([0.0, CORD_Y, z], [12.6, 8.8, 1e6]));
        arch.push(Con::Half {
            nx: 0.0,
            ny: -1.0,
            d: -(CORD_Y - 4.0),
        });
        scene.paint(BONE, soft, arch);
        cased(
            scene,
            soft,
            VERTEBRAL,
            [0.0, CORD_Y + 21.0, z - 5.0],
            [3.6, 11.0, 4.5],
            1.1,
            0.0,
        );
        for side in [-1.0, 1.0] {
            let process = [side * 20.0 * s.size, VERTEBRA_Y + 4.5, z];
            cased(
                scene,
                soft,
                VERTEBRAL,
                process,
                [9.5, 5.6, 4.2],
                1.0,
                side * 0.2,
            );
            let joint = [side * 17.0 * s.size, CORD_Y - 1.0, z - 0.5 * PITCH];
            cased(scene, soft, VERTEBRAL, joint, [5.5, 6.0, 9.2], 1.0, 0.0);
            let nerve = Con::Rod {
                from: [side * 9.5, CORD_Y - 2.0, gap + 1.0],
                to: [side * 27.0 * s.size, VERTEBRA_Y + 3.0, gap - 5.0],
                radii: [1.2, 2.2],
            };
            scene.paint(CORD_WHITE, soft, vec![nerve]);
        }
    }
    let bony = soft | mask(&[BONE, VERTEBRAL]);
    for side in [-1.0, 1.0] {
        let x = side * 20.0 * s.size;
        scene.paint(FAT, bony, vec![column(x, VERTEBRA_Y + 3.0, 3.1, 3.1)]);
        scene.paint(
            BLOOD,
            mask(&[FAT]),
            vec![column(x, VERTEBRA_Y + 3.0, 1.9, 1.9)],
        );
    }
    put(record, "shape", Rec::S(TRUE_SHAPE.into()));
    put(record, "vertebral_artery_x_mm", Rec::F(20.0 * s.size));
    put(record, "vertebra_pitch_mm", Rec::F(PITCH));
}
