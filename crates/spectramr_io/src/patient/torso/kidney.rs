//! Kidneys tilted along the psoas, their pyramids, sinus, pelvis and ureter, and the adrenal glands.

use super::tissues::ADRENAL;
use super::{P, Pose, rod};
use crate::patient::body::*;
use crate::patient::shape::{Scene, mask};
use crate::patient::tissue::*;

/// Share of the excursion of the liver that a kidney follows.
pub const FOLLOWS: f64 = 0.75;

/// One kidney: its own x axis points to its outer border, away from the hilum, whose `side` is that of the body.
#[derive(Clone, Copy, Debug)]
pub struct Kidney {
    pub side: f64,
    pub pose: Pose,
    pub axes: P,
}

impl Kidney {
    /// A point of its own axes, given as if the outer border lay at +x on both sides.
    pub fn own(&self, p: P) -> P {
        [self.side * p[0], p[1], p[2]]
    }

    pub fn at(&self, p: P) -> P {
        self.pose.at(self.own(p))
    }
}

/// Its cortex, ten pyramids that point to the sinus, the fat of the sinus and the renal pelvis.
pub fn draw(scene: &mut Scene, size: f64, organ: f64, grown: f64, breath: &Breath) -> [Kidney; 2] {
    [(-1.0, -18.0), (1.0, -6.0)].map(|(side, z)| {
        // A larger kidney has less room towards the spine.
        let x = side * (64.0 * size + 20.0 * (grown - 1.0));
        let c = breath.carry([x, 36.0 * size - 16.0 * (grown - 1.0), z], FOLLOWS);
        let pose = Pose::new(c, [-0.24 * side, 0.2, 1.0], 0.6 * side);
        let axes = [29.0, 22.5, 54.5].map(|v| v * organ * grown);
        let k = Kidney { side, pose, axes };
        let over = mask(&[FAT, LIVER, SPLEEN, MUSCLE, BLOOD]);
        scene.paint(RENAL_CORTEX, over, vec![pose.solid([0.0; 3], axes)]);
        let [ax, ay, az] = axes;
        let cortex = mask(&[RENAL_CORTEX]);
        let mut cone = |to: P, apex: P, r: f64| {
            let form = pose.rod(k.own(apex), k.own(to), [2.5, r]);
            scene.paint(RENAL_MEDULLA, cortex, vec![form]);
        };
        for (i, h) in [-0.52, -0.17, 0.17, 0.52].into_iter().enumerate() {
            let wide = (1.0f64 - h * h).sqrt();
            for turn in [-1.0f64, 1.0] {
                let angle = turn * (0.75 + 0.12 * (i % 2) as f64);
                let out = 0.6 * wide;
                let to = [
                    out * ax * angle.cos(),
                    out * ay * angle.sin(),
                    1.05 * h * az,
                ];
                cone(to, [0.0, 0.0, 0.7 * h * az], 0.19 * az);
            }
        }
        for end in [-1.0, 1.0] {
            cone(
                [0.05 * ax, 0.0, end * 0.74 * az],
                [0.0, 0.0, end * 0.42 * az],
                0.18 * az,
            );
        }
        let kidney = mask(&[RENAL_CORTEX, RENAL_MEDULLA]);
        let sinus = pose.solid(
            k.own([-0.2 * ax, 0.0, 0.0]),
            [0.4 * ax, 0.33 * ay, 0.5 * az],
        );
        scene.paint(FAT, kidney, vec![sinus]);
        let hilum = pose.rod(
            k.own([-0.3 * ax, 0.0, 0.0]),
            k.own([-1.2 * ax, 0.0, 0.0]),
            [9.0, 9.0],
        );
        scene.paint(FAT, kidney, vec![hilum]);
        k
    })
}

/// The pelvis, its calyces and the ureter down to the pelvic brim, `wide` times as wide as in health.
pub fn drain(k: &Kidney, size: f64, wide: f64) -> Vec<crate::patient::shape::Con> {
    let [ax, _, az] = k.axes;
    let rod_of = |a: P, b: P, r: [f64; 2]| k.pose.rod(k.own(a), k.own(b), r);
    let hilum = k.at([-0.95 * ax, 0.0, -6.0]);
    let [x, y] = [k.side * size, size];
    let turn = [40.0 * x, 26.0 * y, -80.0];
    let calyx = 1.0 + 0.55 * (wide - 1.0);
    vec![
        rod_of(
            [-0.25 * ax, 0.0, 0.0],
            [-0.95 * ax, 0.0, -6.0],
            [5.0 * wide, 2.6 * wide],
        ),
        rod_of(
            [-0.1 * ax, 0.0, -0.34 * az],
            [-0.25 * ax, 0.0, 0.0],
            [2.6 * calyx, 2.4 * calyx],
        ),
        rod_of(
            [-0.1 * ax, 0.0, 0.34 * az],
            [-0.25 * ax, 0.0, 0.0],
            [2.6 * calyx, 2.4 * calyx],
        ),
        rod(hilum, turn, [2.2 * wide, 1.8 * wide]),
        rod(turn, [30.0 * x, 14.0 * y, -170.0], [1.8 * wide, 1.8 * wide]),
    ]
}

/// The two limbs of each adrenal gland, on top of the kidney and to its inner side.
pub fn adrenals(scene: &mut Scene, size: f64, breath: &Breath) {
    for (c, side) in [([-30.0, 33.0, 46.0], -1.0), ([35.0, 27.0, 38.0], 1.0)] {
        let at = breath.carry([c[0] * size, c[1] * size, c[2]], FOLLOWS);
        for lean in [-0.5, 0.55] {
            let limb = Pose::new(at, [0.15 * side, 0.1, 1.0], lean * side);
            let part = limb.solid([0.0, 9.0, 0.0], [2.6, 11.0, 14.0]);
            scene.paint(ADRENAL, mask(&[FAT]), vec![part]);
        }
    }
}
