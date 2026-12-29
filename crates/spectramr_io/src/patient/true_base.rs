//! What lies under the hemispheres of `true_brain`: the cerebellum and the brain stem in their cisterns, the ventricles
//! and the eyes.

use super::body::solid;
use super::brain::{Ell, ell};
use super::late::{DURA, LENS, VITREOUS};
use super::organs::CORD_WHITE;
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::true_brain::{Frame, SIDES, above};

/// The same of the folia of the cerebellum, with the thickness of its grey matter.
const FOLIA: [f64; 4] = [22.0, 8.0, 0.12, 2.2];

/// Cerebellum and brain stem with the water and the tentorium around them, and the cord.
pub(super) fn below(scene: &mut Scene, f: &Frame, phase: f64, t: f64) -> Ell {
    let cerebrum = mask(&[CORTEX, WHITE, DEEP, DURA]);
    let lobe = |side: f64| (f.at(side, [23.0, 37.0, -39.0]), f.semi([28.5, 26.0, 22.5]));
    let vermis = (f.at(1.0, [0.0, 36.0, -35.0]), f.semi([11.0, 21.0, 20.0]));
    let lobes = [lobe(-1.0), lobe(1.0), vermis];
    let grown = |(c, a): ([f64; 3], [f64; 3]), d: f64| solid(c, a.map(|v| v + d));
    // Midbrain, pons and medulla.
    let stem = |d: f64| {
        [
            solid(
                f.at(1.0, [0.0, 7.0, -15.0]),
                f.semi([14.0, 10.0, 10.0]).map(|v| v + d),
            ),
            solid(
                f.at(1.0, [0.0, 7.0, -33.0]),
                f.semi([15.5, 12.0, 13.0]).map(|v| v + d),
            ),
            f.rod(
                1.0,
                [0.0, 13.0, -44.0],
                [0.0, 18.0, -64.0],
                [7.5 + d, 5.5 + d],
            ),
        ]
    };
    for (tissue, over, d) in [(DURA, cerebrum, 2.8), (CSF, cerebrum, 1.7)] {
        for one in lobes {
            scene.paint(tissue, over, vec![grown(one, d)]);
        }
    }
    // The cortex of the temporal lobes faces the cisterns around the stem.
    for (tissue, over, d) in [(CORTEX, mask(&[WHITE]), 1.8 + t), (CSF, cerebrum, 1.8)] {
        for part in stem(d) {
            scene.paint(tissue, over, vec![part, above(-60.0)]);
        }
    }
    for (c, a) in [
        ([0.0, -15.0, -22.0], [10.0, 8.0, 6.0]),
        ([0.0, 21.0, -12.0], [8.0, 5.0, 6.0]),
    ] {
        scene.paint(CSF, cerebrum, vec![solid(f.at(1.0, c), f.semi(a))]);
    }
    let [waves, depth, half, grey] = FOLIA;
    for (c, a) in lobes {
        for (tissue, over, d) in [
            (CB_GREY, mask(&[CSF]), 0.0),
            (CB_WHITE, mask(&[CB_GREY]), grey),
        ] {
            let cleft = Con::Cleft {
                c,
                a: a.map(|v| v - d),
                waves,
                phase,
                half: half + d,
                depth,
            };
            scene.paint(tissue, over, vec![cleft]);
        }
    }
    // The canal of the neck, its cord, the stem and its arms to the cerebellum.
    let neck = mask(&[BONE, MUSCLE, FAT, MARROW]);
    let down = |r: f64| f.rod(1.0, [0.0, 18.0, -60.0], [0.0, 22.0, -130.0], [r, r]);
    scene.paint(BONE, neck, vec![down(12.0)]);
    scene.paint(CSF, neck, vec![down(8.5)]);
    scene.paint(CORD_WHITE, mask(&[CSF]), vec![down(5.0)]);
    let bed = mask(&[CSF, CB_GREY, CORD_WHITE]);
    for part in stem(0.0) {
        scene.paint(CB_WHITE, bed, vec![part]);
    }
    for side in SIDES {
        let arm = f.rod(side, [10.0, 11.0, -34.0], [20.0, 32.0, -36.0], [6.0, 5.0]);
        scene.paint(CB_WHITE, bed, vec![arm]);
    }
    let [x, y, z] = f.at(1.0, [0.0, 37.0, -38.0]);
    ell(x, y, z, f.semi([48.0, 25.0, 21.0]), 0.0)
}

/// The ventricles, joined from the horns of the lateral ones to the fourth. Returns the horns of both sides and the third.
pub(super) fn water(scene: &mut Scene, f: &Frame, vent: f64, [front, back]: [f64; 2]) -> Vec<Ell> {
    let wide = vent.sqrt();
    let over = mask(&[WHITE, DEEP, CORTEX, CSF, CB_GREY, CB_WHITE]);
    let mut out = Vec::new();
    for side in SIDES {
        out.push(f.part(
            side,
            (
                [6.0 * wide, -22.0, 8.0],
                [3.2 * vent * front, 11.0 * wide, 9.5 * wide.min(1.25)],
                -18.0,
            ),
        ));
        out.push(f.part(
            side,
            (
                [21.0 * wide.min(1.2), 31.0, 4.0],
                [4.6 * vent * back, 9.5 * wide, 11.0 * wide.min(1.25)],
                -28.0,
            ),
        ));
        let pipes = [
            // Body, occipital horn, the way down to the temporal horn, the foramen to the third.
            (
                [6.5 * wide, -16.0, 13.5],
                [18.0 * wide.min(1.2), 26.0, 11.0],
                [3.1 * vent, 3.6 * vent],
            ),
            ([21.0, 36.0, 2.0], [16.5, 58.0, 0.5], [3.6 * vent, 1.2]),
            (
                [24.0, 30.0, -4.0],
                [32.0, 12.0, -17.0],
                [3.0 * vent, 2.0 * vent],
            ),
            ([5.0, -13.0, 7.0], [0.0, -7.0, 2.0], [1.3, 1.3]),
        ];
        for (from, to, radii) in pipes {
            scene.paint(VENTRICLE, over, vec![f.rod(side, from, to, radii)]);
        }
    }
    let third = f.part(1.0, ([0.0, 3.0, -2.0], [1.7 * vent, 12.0, 10.5], 0.0));
    let fourth = f.part(
        1.0,
        ([0.0, 20.5, -35.0], [7.0 * wide, 3.8 * vent, 11.0], 0.0),
    );
    let aqueduct = f.rod(1.0, [0.0, 12.0, -9.0], [0.0, 17.5, -27.0], [1.0, 1.1]);
    out.push(third);
    for one in &out {
        scene.paint(VENTRICLE, over, vec![one.inside()]);
    }
    scene.paint(VENTRICLE, over, vec![fourth.inside()]);
    scene.paint(VENTRICLE, over, vec![aqueduct]);
    out
}

/// Both eyes in the fat of their orbits, with the lens, the optic nerve and two muscles.
pub(super) fn eyes(scene: &mut Scene, f: &Frame) {
    let head = mask(&[BACKGROUND, FAT, MUSCLE, BONE, MARROW]);
    let inside = head | mask(&super::brain::INTRACRANIAL);
    let z = -40.0;
    for side in SIDES {
        let c = f.at(side, [31.0, -66.0, z]);
        let at = |x: f64, y: f64, dz: f64| [c[0] - side * x, c[1] + y, z + dz];
        let orbit = |d: f64| solid(at(4.0, 12.0, 0.0), [16.0 + d, 25.0 + d, 16.0 + d]);
        scene.paint(BONE, inside, vec![orbit(1.6)]);
        scene.paint(FAT, inside, vec![orbit(0.0)]);
        // The lids.
        scene.paint(FAT, mask(&[BACKGROUND, BONE]), vec![solid(c, [14.5; 3])]);
        let bed = mask(&[FAT]);
        for x in [-9.0, 9.5] {
            let muscle = Con::Rod {
                from: at(x, 3.0, 0.0),
                to: at(12.0, 34.0, 1.0),
                radii: [2.0, 1.6],
            };
            scene.paint(MUSCLE, bed, vec![muscle]);
        }
        let over = mask(&[FAT, MUSCLE, BONE, CSF]);
        let nerve = |r: f64| Con::Rod {
            from: at(0.5, 11.0, 0.0),
            to: f.at(side, [4.0, -18.0, -24.0]),
            radii: [r, r],
        };
        scene.paint(CSF, over, vec![nerve(2.6)]);
        scene.paint(WHITE, over | mask(&[CORTEX]), vec![nerve(1.7)]);
        scene.paint(DURA, inside, vec![solid(c, [12.0; 3])]);
        scene.paint(VITREOUS, mask(&[DURA]), vec![solid(c, [11.2; 3])]);
        scene.paint(
            LENS,
            mask(&[VITREOUS]),
            vec![solid(at(0.0, -8.0, 0.0), [4.6, 2.0, 4.6])],
        );
    }
}
