//! Both hips and the pelvis between them: a coronal slice through the middle of the femoral heads. x runs to the
//! patient's left, y from superior (negative) to inferior and z from the back to the front. The head of the femur, its
//! cartilage and the cup are balls of one centre, so each layer has one thickness. Sizes are assumptions but for the angle
//! of the neck to the shaft (10.1016/j.crad.2019.06.032, 123 degrees with a deviation of 4).

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::organs::VERTEBRAL;
use super::shape::{Con, Scene, mask};
use super::structure::LIGAMENT;
use super::tissue::*;
use super::{Anat, pelvis};

pub struct Hip {
    /// The centre of the head on the patient's left; the other one is its mirror image.
    pub head: [f64; 3],
    pub radius: f64,
    /// The radii of the surface of the head, of the cup and of the bone of the cup.
    pub layers: [f64; 3],
    /// Where the neck meets the shaft.
    pub base: [f64; 3],
}

/// The way the cup opens on the left: down, outwards and to the front.
pub(super) const OPEN: [f64; 3] = [0.70, 0.66, 0.27];
/// The rim of the cup lies so far, in radii of the head, beyond its centre.
pub(super) const RIM_AT: f64 = 0.12;
pub(super) const SIDES: [f64; 2] = [1.0, -1.0];

pub(super) fn ball(c: [f64; 3], r: f64) -> Con {
    solid(c, [r; 3])
}

pub(super) fn beyond(c: [f64; 3], r: f64) -> Con {
    outside(c, [r; 3])
}

impl Hip {
    pub(super) fn centre(&self, side: f64) -> [f64; 3] {
        [side * self.head[0], self.head[1], self.head[2]]
    }

    /// Not more than `mm` from the centre of a head towards where its cup opens, or not less.
    pub(super) fn cup(&self, side: f64, mm: f64, less: bool) -> Con {
        let s = if less { 1.0 } else { -1.0 };
        let c = self.centre(side);
        let n = [side * OPEN[0], OPEN[1], OPEN[2]];
        let at: f64 = (0..3).map(|i| n[i] * c[i]).sum();
        Con::Plane {
            n: n.map(|v| s * v),
            d: s * (at + mm),
        }
    }
}

pub(super) fn build(dr: &mut Draws, scene: &mut Scene, record: &mut Record) -> Anat {
    let size = dr.range(0.94, 1.06);
    let fat = dr.range(12.0, 28.0);
    let radius = dr.range(22.5, 25.5) * size;
    let layer = dr.range(1.3, 2.0);
    let angle = dr.range(119.0, 127.0f64);
    let bladder = dr.range(0.8, 1.2);

    let turned = (180.0 - angle).to_radians();
    let head = [89.0 * size, 0.0, 0.0];
    let reach = 48.0 * size;
    let base = [
        head[0] + reach * turned.sin(),
        head[1] + reach * turned.cos(),
        0.0,
    ];
    let film = 0.6;
    let hip = Hip {
        head,
        radius,
        layers: [
            radius + layer,
            radius + layer + film,
            radius + 2.0 * layer + film,
        ],
        base,
    };
    pelvis::trunk(scene, size, fat);
    pelvis::ring(scene, size, bladder);
    for side in SIDES {
        joint(scene, &hip, side, size);
    }

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "head_centres_mm", {
        let mut both = Record::new();
        put(&mut both, "left", floats(&hip.centre(1.0)));
        put(&mut both, "right", floats(&hip.centre(-1.0)));
        Rec::M(both)
    });
    put(record, "head_radius_mm", Rec::F(radius));
    put(record, "cartilage_mm", Rec::F(layer));
    put(record, "neck_shaft_deg", Rec::F(angle));
    Anat::Hip(hip)
}

/// One femur in its cup.
fn joint(scene: &mut Scene, hip: &Hip, side: f64, size: f64) {
    let c = hip.centre(side);
    let r = hip.radius;
    let [surface, cup, bone] = hip.layers;
    let soft = mask(&[FAT, MUSCLE]);
    let any = soft | mask(&[BONE, VERTEBRAL]);
    let rim = RIM_AT * r;
    let mirrored = |p: [f64; 3]| [side * p[0], p[1], p[2]];
    let base = hip.base;
    let from_base = |x: f64, y: f64, z: f64| mirrored([base[0] + x * size, base[1] + y * size, z]);
    let deep =
        |outer: f64, inner: f64| vec![ball(c, outer), beyond(c, inner), hip.cup(side, rim, true)];

    // The dense bone behind the cartilage of the cup, fat in its pit, the capsule from the rim to the neck.
    scene.paint(
        BONE,
        any,
        vec![ball(c, bone + 1.8), hip.cup(side, rim, true)],
    );
    let neck = |r: [f64; 2]| Con::Rod {
        from: c,
        to: mirrored(base),
        radii: r.map(|v| v * size),
    };
    let open = hip.cup(side, rim, false);
    scene.paint(FAT, soft, vec![ball(c, surface + 9.0), open]);
    scene.paint(LIGAMENT, soft, vec![neck([27.0, 20.0]), open]);
    scene.paint(FAT, mask(&[LIGAMENT]), vec![neck([24.6, 18.0]), open]);
    scene.paint(FLUID, soft, vec![neck([15.2, 17.3]), open]);
    scene.paint(FLUID, any, vec![ball(c, cup)]);
    let pit = ball(
        [c[0] - side * 0.95 * bone, c[1] + 0.45 * bone, c[2]],
        0.62 * r,
    );
    let mut layer = deep(bone, cup);
    scene.paint(CARTILAGE, mask(&[BONE]), layer.clone());
    layer.push(pit);
    scene.paint(FAT, mask(&[CARTILAGE]), layer);
    // The labrum sits on the whole rim.
    let ring = |lo: f64, hi: f64| [hip.cup(side, hi, true), hip.cup(side, lo, false)];
    let [upper, lower] = ring(rim - 0.5, rim + 5.5);
    let lip = vec![ball(c, bone + 2.5), beyond(c, surface + 0.3), upper, lower];
    scene.paint(MENISCUS, soft | mask(&[FLUID, LIGAMENT]), lip);

    let bed = soft | mask(&[FLUID, LIGAMENT]);
    let covered = vec![ball(c, surface), hip.cup(side, 0.45 * r, true)];
    scene.paint(CARTILAGE, mask(&[FLUID]), covered);
    let femur = |scene: &mut Scene, tissue: u8, over: u64, d: f64, tube: [f64; 2]| {
        let shaft = Con::Rod {
            from: from_base(3.0, 6.0, 0.0),
            to: from_base(-14.0, 230.0, 0.0),
            radii: tube.map(|v| v * size),
        };
        let great = solid(
            from_base(9.0, -9.0, -5.0),
            [12.0, 18.0, 15.0].map(|v| v * size - d),
        );
        let small = solid(
            from_base(-13.0, 25.0, -7.0),
            [9.0, 10.0, 8.0].map(|v| v * size - d),
        );
        for one in [
            shaft,
            great,
            small,
            neck([14.0 - d, 16.5 - d]),
            ball(c, r - d),
        ] {
            scene.paint(tissue, over, vec![one]);
        }
    };
    femur(scene, BONE, bed | mask(&[CARTILAGE]), 0.0, [17.0, 14.0]);
    femur(scene, MARROW, mask(&[BONE]), 1.4, [14.8, 7.0]);
    // Red marrow stays in the neck.
    let red = Con::Rod {
        from: [c[0] + side * 0.75 * r, c[1] + 0.5 * r, 0.0],
        to: from_base(-3.0, 3.0, 0.0),
        radii: [9.5 * size, 11.0 * size],
    };
    scene.paint(VERTEBRAL, mask(&[MARROW]), vec![red, beyond(c, 0.9 * r)]);
}
