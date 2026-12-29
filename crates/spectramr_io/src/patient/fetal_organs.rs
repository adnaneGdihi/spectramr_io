//! The organs in the trunk of the fetus of `super::fetus`: lungs, heart, liver, stomach, kidneys, bladder and spine. The
//! volume of the lungs follows the week; the other volumes, and every place and shape, are assumptions.

use super::body::*;
use super::draw::{Rec, Record, put};
use super::organs::{AMNIOTIC, FETAL_BODY};
use super::parts::{FETAL_KIDNEY, FETAL_LIVER, FETAL_LUNG};
use super::shape::{Scene, mask};
use super::tissue::{BONE, CSF};
use std::f64::consts::PI;

/// Both lungs, ml, at 23 weeks and at term, exponential between (Baker 1994, 10.1097/00006250-199406000-00010).
const LUNGS_ML: [(f64, f64); 2] = [(23.0, 21.0), (40.0, 94.0)];

/// `(name, tissue, centre, shape, volume over that of both lungs, how many)`. Centre and shape are shares of the semi-axes
/// of the trunk: to the front, to the left and to the feet. One of a pair is mirrored.
type Organ = (&'static str, u8, [f64; 3], [f64; 3], f64, usize);
const ORGANS: [Organ; 6] = [
    (
        "lungs",
        FETAL_LUNG,
        [0.0, 0.45, -0.42],
        [0.55, 0.33, 0.33],
        1.0,
        2,
    ),
    (
        "heart",
        MYOCARDIUM,
        [0.33, 0.1, -0.36],
        [0.33, 0.33, 0.25],
        0.27,
        1,
    ),
    (
        "liver",
        FETAL_LIVER,
        [0.18, -0.12, 0.1],
        [0.62, 0.66, 0.26],
        1.35,
        1,
    ),
    (
        "stomach",
        AMNIOTIC,
        [0.0, 0.52, 0.2],
        [0.2, 0.2, 0.16],
        0.05,
        1,
    ),
    (
        "kidneys",
        FETAL_KIDNEY,
        [-0.5, 0.36, 0.38],
        [0.22, 0.2, 0.2],
        0.27,
        2,
    ),
    (
        "bladder",
        AMNIOTIC,
        [0.4, 0.0, 0.74],
        [0.2, 0.2, 0.14],
        0.08,
        1,
    ),
];

/// The volume of both lungs at `weeks`, ml.
fn lungs(weeks: f64) -> f64 {
    let [(w0, v0), (w1, v1)] = LUNGS_ML;
    v0 * ((v1 / v0).ln() * (weeks - w0) / (w1 - w0)).exp()
}

/// `face` is the direction of its front along x; its head lies towards the mother's feet.
pub(super) fn draw(
    scene: &mut Scene,
    record: &mut Record,
    (c, a): ([f64; 3], [f64; 3]),
    (face, weeks): (f64, f64),
) {
    let place = |[front, left, down]: [f64; 3], side: f64| {
        [
            c[0] + face * front * a[0],
            c[1] - face * side * left * a[1],
            c[2] + down * a[2],
        ]
    };
    let body = mask(&[FETAL_BODY]);
    let back = place([-0.76, 0.0, 0.0], 1.0);
    scene.paint(
        BONE,
        body,
        vec![solid(back, [0.13 * a[0], 0.15 * a[1], 0.92 * a[2]])],
    );
    let canal = [back[0] - 0.02 * face * a[0], back[1], back[2]];
    let inside = solid(canal, [0.06 * a[0], 0.08 * a[1], 0.85 * a[2]]);
    scene.paint(CSF, mask(&[BONE]), vec![inside]);
    let mut said = Record::new();
    for (name, tissue, at, shape, share, count) in ORGANS {
        let ml = share * lungs(weeks);
        let own: [f64; 3] = std::array::from_fn(|i| shape[i] * a[i]);
        let whole = 4.0 / 3.0 * PI * own.iter().product::<f64>() * 1e-3 * count as f64;
        let axes = own.map(|v| v * (ml / whole).cbrt());
        for side in [1.0, -1.0].into_iter().take(count) {
            // Later organs displace the earlier ones.
            let over = body | mask(&[FETAL_LUNG, FETAL_LIVER]);
            scene.paint(tissue, over, vec![solid(place(at, side), axes)]);
        }
        if tissue == MYOCARDIUM {
            for side in [1.0, -1.0] {
                let mut p = place(at, 1.0);
                p[1] += 0.42 * side * axes[1];
                let chamber = [0.62 * axes[0], 0.32 * axes[1], 0.62 * axes[2]];
                scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![solid(p, chamber)]);
            }
        }
        put(&mut said, name, Rec::F(ml));
    }
    put(record, "fetal_organs_ml", Rec::M(said));
}
