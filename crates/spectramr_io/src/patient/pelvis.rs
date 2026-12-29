//! What lies around the joints of `hip`: skin, fat and muscles, the bones of the ring, the bladder and the bowel.

use super::body::*;
use super::hip::SIDES;
use super::organs::VERTEBRAL;
use super::shape::{ANY, Con, Scene, mask, turn};
use super::tissue::*;

fn half_y(down: f64, y: f64) -> Con {
    Con::Half {
        nx: 0.0,
        ny: down,
        d: down * y,
    }
}

/// The skin, the fat and the muscles of the buttocks and the thighs, with fat between them.
pub(super) fn trunk(scene: &mut Scene, size: f64, fat: f64) {
    let wide = (158.0 + fat) * size;
    let hull = |d: f64| {
        vec![
            solid([0.0; 3], [wide - d, 1e6, 112.0 - d]),
            half_y(1.0, 10.0),
        ]
    };
    // It rounds off to the buttocks.
    let seat = |d: f64| solid([0.0, 10.0, 0.0], [wide - d, 74.0 - d, 112.0 - d]);
    let thigh = |side: f64, d: f64| Con::Rod {
        from: [side * 87.0 * size, 24.0, 0.0],
        to: [side * 98.0 * size, 270.0, 0.0],
        radii: [(71.0 + fat) * size - d, (54.0 + fat) * size - d],
    };
    let flesh = mask(&[FAT]);
    for (tissue, over, d) in [(FAT, ANY, 0.0), (MUSCLE, flesh, fat)] {
        scene.paint(tissue, over, hull(d));
        for one in [seat(d), thigh(1.0, d), thigh(-1.0, d)] {
            scene.paint(tissue, over, vec![one]);
        }
    }
    let muscle = mask(&[MUSCLE]);
    for side in SIDES {
        let sheet = |c: [f64; 3], a: [f64; 3], angle: f64| Con::Turned {
            c: [side * c[0] * size, c[1], c[2]],
            a,
            q: turn([0.0, 0.0, 1.0], side * angle),
            within: true,
        };
        // Between the gluteal muscles, under the tensor of the fascia, and between the adductors.
        for one in [
            sheet([128.0, -62.0, 0.0], [1.6, 62.0, 80.0], 0.16),
            sheet([112.0, -52.0, 0.0], [1.0, 44.0, 60.0], 0.30),
            sheet([160.0, 70.0, 0.0], [1.4, 90.0, 60.0], -0.04),
            sheet([62.0, 105.0, 0.0], [1.3, 60.0, 60.0], -0.22),
            sheet([88.0, 120.0, 0.0], [1.3, 60.0, 60.0], -0.12),
        ] {
            scene.paint(FAT, muscle, vec![one]);
        }
    }
}

/// The bones of the ring, the bladder in it and the bowel above.
pub(super) fn ring(scene: &mut Scene, size: f64, bladder: f64) {
    let soft = mask(&[FAT, MUSCLE]);
    let at = |side: f64, c: [f64; 3]| [side * c[0] * size, c[1], c[2]];
    // The belly above the wings, with the muscles that run from the spine over the joint.
    let belly = solid([0.0, -200.0, 10.0], [118.0 * size, 125.0, 74.0]);
    scene.paint(FAT, soft, vec![belly]);
    for (x, y, z, r) in [
        (-72.0, -168.0, 34.0, 24.0),
        (74.0, -150.0, 30.0, 20.0),
        (8.0, -176.0, 42.0, 26.0),
    ] {
        let gut = solid([x * size, y, z], [r, 1.3 * r, r]);
        scene.paint(BOWEL, mask(&[FAT]), vec![gut, belly]);
    }
    for side in SIDES {
        let psoas = Con::Rod {
            from: at(side, [42.0, -230.0, -16.0]),
            to: at(side, [88.0, -28.0, 30.0]),
            radii: [23.0, 15.0],
        };
        scene.paint(MUSCLE, mask(&[FAT, BOWEL]), vec![psoas]);
    }
    let cavity = solid([0.0, -48.0, 8.0], [55.0 * size, 88.0, 62.0]);
    scene.paint(FAT, soft, vec![cavity]);
    for (x, y, z, r) in [
        (-26.0, -82.0, 12.0, 17.0),
        (12.0, -92.0, 20.0, 19.0),
        (30.0, -66.0, 0.0, 14.0),
    ] {
        scene.paint(
            BOWEL,
            mask(&[FAT]),
            vec![solid([x, y, z], [r * 1.3, r, 30.0]), cavity],
        );
        scene.paint(
            GAS,
            mask(&[BOWEL]),
            vec![solid([x, y, z + 14.0], [r * 0.6, r * 0.5, 9.0])],
        );
    }
    let full = [36.0, 23.0, 27.0].map(|v| v * bladder);
    let vessel = |d: f64| solid([0.0, -12.0, 12.0], full.map(|v| v + d));
    scene.paint(MUSCLE, soft, vec![vessel(3.0)]);
    scene.paint(URINE, mask(&[MUSCLE]), vec![vessel(0.0)]);
    let bony = |scene: &mut Scene, of: &dyn Fn(f64) -> Con| {
        scene.paint(BONE, soft, vec![of(0.0)]);
        scene.paint(VERTEBRAL, mask(&[BONE]), vec![of(1.6)]);
    };
    bony(scene, &|d| {
        solid([0.0, -92.0, -62.0], [54.0 * size - d, 44.0 - d, 20.0 - d])
    });
    bony(scene, &|d| {
        solid([0.0, -190.0, -26.0], [25.0 * size - d, 80.0 - d, 18.0 - d])
    });
    for side in SIDES {
        // The wing, the body over the cup, the wall inside it, the seat bone and the two branches of the pubis.
        let wing = |d: f64| Con::Turned {
            c: at(side, [97.0, -92.0, -14.0]),
            a: [9.0 - d, 56.0 - d, 50.0 - d],
            q: turn([0.0, 0.0, 1.0], side * -0.36),
            within: true,
        };
        let rod = |a: [f64; 3], b: [f64; 3], r: [f64; 2]| {
            move |d: f64| Con::Rod {
                from: at(side, a),
                to: at(side, b),
                radii: r.map(|v| v - d),
            }
        };
        bony(scene, &wing);
        bony(scene, &|d| {
            solid(
                at(side, [80.0, -34.0, -4.0]),
                [23.0 - d, 28.0 - d, 23.0 - d],
            )
        });
        bony(
            scene,
            &rod([60.0, -26.0, -4.0], [59.0, 22.0, -10.0], [8.0, 9.0]),
        );
        bony(scene, &|d| {
            solid(
                at(side, [64.0, 44.0, -26.0]),
                [14.0 - d, 26.0 - d, 15.0 - d],
            )
        });
        bony(
            scene,
            &rod([62.0, 16.0, 14.0], [12.0, 34.0, 42.0], [9.0, 7.5]),
        );
        bony(
            scene,
            &rod([60.0, 62.0, -18.0], [13.0, 48.0, 38.0], [6.5, 6.0]),
        );
        let vessels = |x: f64, r: f64| Con::Rod {
            from: at(side, [x - 12.0, -70.0, 44.0]),
            to: at(side, [x, 130.0, 50.0]),
            radii: [r, r],
        };
        scene.paint(BLOOD, soft, vec![vessels(76.0, 4.5)]);
        scene.paint(BLOOD, soft, vec![vessels(63.0, 5.5)]);
    }
    let gristle = solid([0.0, 38.0, 42.0], [6.0, 15.0, 8.0]);
    scene.paint(CARTILAGE, soft, vec![gristle]);
}
