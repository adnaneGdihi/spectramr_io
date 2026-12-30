//! The female pelvis: a uterus bent forward over the bladder, its layers and cervix, two ovaries with follicles,
//! the vagina and the rectum. The reference slice passes the body of the uterus and the ovaries.

use super::pelvis::{self, Frame};
use super::tissues::*;
use super::{P, PELVIS_DRAWS, Pose, abdomen, add, between, gut, rod};
use crate::patient::body::*;
use crate::patient::draw::{Draws, Rec, Record, floats, put};
use crate::patient::organs::MYOMETRIUM;
use crate::patient::shape::{Scene, mask};
use crate::patient::tissue::*;
use crate::patient::{Phase, Spec, detail};
use std::f64::consts::TAU;

/// What the diseases of a female pelvis need to know of it.
pub struct Female {
    /// The body of the uterus: its own z axis runs to the fundus.
    pub uterus: Pose,
    pub axes: P,
    /// Semi-axes of the endometrium.
    pub lining: P,
    /// Right and left.
    pub ovaries: [Pose; 2],
    pub ovary_axes: P,
}

/// Semi-axes of the body of a uterus and of an ovary. With the cervix they hold the 62 ml and the 7 ml of
/// 10.3389/fmed.2026.1765600.
const BODY: P = [22.5, 19.5, 27.5];
const OVARY_AXES: P = [9.5, 11.0, 16.0];
/// The slice at 0 lies this far above the middle of a prostate.
pub const UP: f64 = 64.0;
/// Heights and depths of the loops of bowel above the pelvis.
const LOOPS: [(f64, f64); 7] = [
    (100.0, -56.0),
    (112.0, -26.0),
    (126.0, -50.0),
    (140.0, -18.0),
    (154.0, -46.0),
    (168.0, -14.0),
    (182.0, -44.0),
];

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    phase: Phase,
    spec: &Spec,
) -> Female {
    let size = pelvis::size(dr);
    let fat = dr.range(20.0, 34.0);
    let organ = dr.range(0.88, 1.12);
    let half_lining = dr.range(2.0, 4.5);
    let full = dr.range(0.75, 1.1);
    let gas = dr.range(0.4, 0.9);
    let breath = Breath::new(dr.range(6.0, 15.0), phase);
    let mut own = Draws::own(spec.seed, PELVIS_DRAWS);
    let f = Frame {
        size,
        fat,
        lift: breath.lift(),
        up: UP,
        joined: detail::has(spec, detail::JOINED),
    };
    pelvis::draw(scene, &f);
    pelvis::rectum(scene, &f, 7.0, gas);
    if f.joined {
        abdomen::bowel_below(scene, spec, f.cavity(), &breath, pelvis::BELOW - UP);
    } else {
        gut::loops(scene, size, f.cavity(), -UP, &LOOPS);
    }

    let soft = mask(&[FAT, MUSCLE, BOWEL, FLUID]);
    let bladder = [38.0, 25.0, 22.0].map(|v| v * full);
    let c = f.at(1.0, [0.0, -36.0, 14.0 + bladder[2]]);
    scene.paint(MUSCLE, soft, vec![solid(c, bladder.map(|v| v + 3.0))]);
    scene.paint(URINE, mask(&[MUSCLE]), vec![solid(c, bladder)]);
    pelvis::sling(scene, &f);

    // Body, junctional zone and endometrium, one inside the other.
    let lean = own.range(0.7, 1.2);
    let uterus = Pose::new([own.range(-4.0, 4.0), -4.0, 4.0], [0.0, -lean, 1.0], 0.0);
    let axes = BODY.map(|v| v * organ);
    let over = soft | mask(&[URINE, BLOOD]);
    let isthmus = uterus.at([0.0, 0.0, -0.8 * axes[2]]);
    let mouth = add(isthmus, [0.0, 14.0, -24.0].map(|v| v * organ));
    let neck = |r: [f64; 2]| rod(isthmus, mouth, r);
    // The vagina, flat from front to back, with a thin line of fluid.
    let opening = f.at(1.0, [0.0, 4.0, -42.0]);
    let axis: P = std::array::from_fn(|i| mouth[i] - opening[i]);
    let long = 0.5 * axis.iter().map(|v| v * v).sum::<f64>().sqrt();
    let tube = Pose::new(between(mouth, opening, 0.5), axis, 0.0);
    let flat = tube.solid([0.0; 3], [16.0, 5.5, 1.08 * long]);
    scene.paint(MUSCLE, soft, vec![flat]);
    let line = tube.solid([0.0; 3], [12.0, 0.9, long]);
    scene.paint(FLUID, mask(&[MUSCLE]), vec![line]);
    scene.paint(CERVIX, over, vec![neck([12.5 * organ, 12.0 * organ])]);
    let body = |a: P| vec![uterus.solid([0.0; 3], a)];
    scene.paint(MYOMETRIUM, over | mask(&[CERVIX]), body(axes));
    let lining = [0.56 * axes[0], half_lining, 0.62 * axes[2]];
    let zone = lining.map(|v| v + 5.0 * organ);
    scene.paint(JUNCTIONAL, mask(&[MYOMETRIUM]), body(zone));
    scene.paint(ENDOMETRIUM, mask(&[MYOMETRIUM, JUNCTIONAL]), body(lining));
    scene.paint(
        JUNCTIONAL,
        mask(&[CERVIX, MYOMETRIUM]),
        vec![neck([6.5, 6.5])],
    );
    let canal = mask(&[JUNCTIONAL, CERVIX]);
    scene.paint(ENDOMETRIUM, canal, vec![neck([3.2, 3.5])]);
    scene.paint(FLUID, mask(&[ENDOMETRIUM]), vec![neck([0.8, 1.2])]);

    let ovary_axes = OVARY_AXES.map(|v| v * organ);
    let mut follicles = 0;
    let ovaries = [-1.0, 1.0].map(|side| {
        let c = [
            side * own.range(41.0, 48.0) * size,
            own.range(8.0, 18.0),
            own.range(-3.0, 5.0),
        ];
        let ovary = Pose::new(c, [0.3 * side, own.range(-0.4, 0.4), 1.0], 0.0);
        // The tube to the ovary and the round ligament to the groin.
        let corner = uterus.at([side * 0.7 * axes[0], 0.0, 0.62 * axes[2]]);
        for (to, radii) in [
            (add(c, [side * 4.0, -8.0, 8.0]), [2.4, 1.8]),
            (f.at(side, [80.0, -62.0, 40.0]), [2.2, 1.6]),
        ] {
            scene.paint(MUSCLE, mask(&[FAT]), vec![rod(corner, to, radii)]);
        }
        scene.paint(OVARY, over, vec![ovary.solid([0.0; 3], ovary_axes)]);
        // Follicles in a ring under the surface, one of them larger.
        let count = 5 + own.below(3);
        let start = own.range(0.0, TAU);
        for i in 0..count {
            let r = if i == 0 {
                own.range(3.0, 7.0)
            } else {
                own.range(1.6, 3.2)
            };
            let (sn, cs) = (start + TAU * i as f64 / count as f64).sin_cos();
            let keep = |a: f64| 0.9 * (a - r - 0.8).max(0.0);
            let across = 0.27 * ovary_axes[0] * own.range(-1.0, 1.0);
            let at = ovary.at([across, keep(ovary_axes[1]) * cs, keep(ovary_axes[2]) * sn]);
            scene.paint(FLUID, mask(&[OVARY]), vec![solid(at, [r; 3])]);
        }
        follicles += count as i64;
        ovary
    });

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "uterus_centre_mm", floats(&uterus.c));
    put(record, "uterus_semi_axes_mm", floats(&axes));
    put(record, "endometrium_mm", Rec::F(2.0 * half_lining));
    put(record, "ovary_right_centre_mm", floats(&ovaries[0].c));
    put(record, "ovary_left_centre_mm", floats(&ovaries[1].c));
    put(record, "follicles", Rec::I(follicles));
    Female {
        uterus,
        axes,
        lining,
        ovaries,
        ovary_axes,
    }
}
