//! The analytic neck: an axial slice at the height of the thyroid and the common carotid arteries.
//! Everything but the thyroid runs along z without an end. Swallowing and breathing do not move it.

use super::body::*;
use super::detail::{self, TRUE_SHAPE};
use super::draw::{Draws, Rec, Record, floats, put};
use super::organs::*;
use super::shape::{ANY, Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Spec, true_neck};

/// The middle of the windpipe, of the vertebral body and of the cord, mm.
pub(super) const THROAT: f64 = -27.0;
pub(super) const VERTEBRA_Y: f64 = 12.0;
pub(super) const CORD_Y: f64 = VERTEBRA_Y + 18.5;

/// What the diseases of a neck need to know of it.
pub struct Neck {
    /// The middle of the lobe on the patient's left and its semi-axes.
    pub lobe: [f64; 3],
    pub semi: [f64; 3],
    /// The place behind the vessels of the left side.
    pub beside: [f64; 2],
    pub cord: [f64; 2],
}

/// What the seed has drawn, for `true_neck`.
pub(super) struct Sizes {
    pub size: f64,
    pub airway: f64,
    pub gland: f64,
}

pub(super) fn build(dr: &mut Draws, scene: &mut Scene, record: &mut Record, spec: &Spec) -> Anat {
    let size = dr.range(0.93, 1.07);
    let fat = dr.range(4.0, 11.0);
    let airway = dr.range(7.5, 9.5);
    let gland = dr.range(0.85, 1.2);
    // The diameters of `vessel_anatomy.carotid_net`, 6.1 to 6.5 mm.
    let carotid = dr.range(2.8, 3.5);
    let jugular = [dr.range(4.0, 6.5), dr.range(4.0, 6.5)];

    let shape = detail::has(spec, TRUE_SHAPE);
    let sizes = Sizes {
        size,
        airway,
        gland,
    };

    let shell = |d: f64| column(0.0, 6.0, 62.0 * size + fat - d, 66.0 * size + fat - d);
    scene.paint(FAT, ANY, vec![shell(0.0)]);
    let fat_only = mask(&[FAT]);
    scene.paint(MUSCLE, fat_only, vec![shell(fat)]);
    let muscle = mask(&[MUSCLE]);
    // Fat between the muscles: around the viscera and the vessels, and behind the neck.
    let visceral = column(0.0, -24.0, 46.0 * size, 27.0);
    scene.paint(FAT, muscle, vec![shell(fat + 3.0), visceral]);
    for s in [-1.0, 1.0] {
        let strip = |x: f64, y: f64, a: [f64; 2], rot: f64| Con::In {
            c: [s * x * size, y, 0.0],
            a: [a[0], a[1], 1e6],
            rot: s * rot,
        };
        let plane = strip(30.0, 32.0, [26.0, 1.2], -0.5);
        scene.paint(FAT, muscle, vec![plane]);
        scene.paint(FAT, muscle, vec![strip(24.0, 46.0, [20.0, 1.0], -0.9)]);
        // Sternocleidomastoid, then the strap muscles.
        scene.paint(
            MUSCLE,
            fat_only,
            vec![strip(43.0, -22.0, [6.5, 17.0], -0.45)],
        );
        scene.paint(
            MUSCLE,
            fat_only,
            vec![strip(12.0, -45.0, [11.0, 2.2], 0.25)],
        );
    }
    let throat = THROAT;
    let soft = mask(&[FAT, MUSCLE]);
    scene.paint(MUSCLE, fat_only, vec![column(3.0, throat + 15.0, 8.0, 4.0)]);
    let wall = soft | mask(&[THYROID]);
    if shape {
        true_neck::gland(scene, soft, &sizes);
        true_neck::airway(scene, record, &sizes);
    } else {
        gland_and_windpipe(scene, &sizes);
    }

    // Carotid and jugular of a side lie apart, so that each is a region of its own.
    let mut vessels = Record::new();
    let x = airway + 21.0 * gland.max(1.0);
    for (s, side, r) in [(1.0, "left", jugular[0]), (-1.0, "right", jugular[1])] {
        for (name, at, y, r) in [
            ("carotid", x, -10.0, carotid),
            ("jugular", x + carotid + r + 3.0, -13.0, r),
        ] {
            scene.paint(BLOOD, wall, vec![column(s * at, y, r, r)]);
            put(
                &mut vessels,
                &format!("{name}_{side}"),
                floats(&[s * at, y, r]),
            );
        }
    }

    let canal = [0.0, CORD_Y];
    if shape {
        true_neck::spine(scene, record, &sizes);
    } else {
        vertebra(scene, size);
    }
    let bony = mask(&[BONE, VERTEBRAL]) | if shape { fat_only } else { 0 };
    scene.paint(CSF, bony, vec![column(canal[0], canal[1], 11.5, 7.5)]);
    scene.paint(
        CORD_WHITE,
        mask(&[CSF]),
        vec![column(canal[0], canal[1], 6.4, 4.0)],
    );
    let grey = |x: f64, y: f64, a: [f64; 2]| vec![column(x, canal[1] + y, a[0], a[1])];
    for s in [-1.0, 1.0] {
        let horns = Con::In {
            c: [s * 2.0, canal[1], 0.0],
            a: [0.9, 2.6, 1e6],
            rot: 0.3 * s,
        };
        scene.paint(CORD_GREY, mask(&[CORD_WHITE]), vec![horns]);
    }
    scene.paint(CORD_GREY, mask(&[CORD_WHITE]), grey(0.0, 0.0, [2.2, 0.7]));

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "airway_radius_mm", Rec::F(airway));
    put(record, "vessels", Rec::M(vessels));
    Anat::Neck(Neck {
        lobe: [airway + 8.5, throat + 1.0, 0.0],
        semi: [8.5 * gland, 13.0 * gland, 26.0 * gland],
        beside: [x + 12.0, 4.0],
        cord: canal,
    })
}

fn gland_and_windpipe(scene: &mut Scene, s: &Sizes) {
    let (airway, gland, throat) = (s.airway, s.gland, THROAT);
    let soft = mask(&[FAT, MUSCLE]);
    for s in [-1.0, 1.0] {
        let lobe = solid(
            [s * (airway + 8.5), throat + 1.0, 0.0],
            [8.5 * gland, 13.0 * gland, 26.0 * gland],
        );
        scene.paint(THYROID, soft, vec![lobe]);
    }
    let isthmus = solid([0.0, throat - airway - 3.5, -4.0], [13.0, 3.2 * gland, 9.0]);
    scene.paint(THYROID, soft, vec![isthmus]);
    let round = |r: f64| vec![column(0.0, throat, r, r)];
    let wall = soft | mask(&[THYROID]);
    scene.paint(CARTILAGE, wall, round(airway + 2.0));
    scene.paint(GAS, mask(&[CARTILAGE]), round(airway));
}

fn vertebra(scene: &mut Scene, size: f64) {
    let soft = mask(&[FAT, MUSCLE]);
    // Vertebra: body, transverse processes, the ring of the canal, the spinous process.
    let y = VERTEBRA_Y;
    let bones = |scene: &mut Scene, x: f64, y: f64, a: [f64; 2], rot: f64| {
        cased(
            scene,
            soft,
            VERTEBRAL,
            [x, y, 0.0],
            [a[0], a[1], 1e6],
            1.2,
            rot,
        );
    };
    for s in [-1.0, 1.0] {
        bones(scene, s * 19.0 * size, y + 6.0, [9.0, 4.0], 0.35 * s);
    }
    bones(scene, 0.0, y + 36.0, [4.0, 12.0], 0.0);
    let canal = [0.0, CORD_Y];
    let ring = mask(&[FAT, MUSCLE, BONE, VERTEBRAL]);
    scene.paint(BONE, ring, vec![column(canal[0], canal[1], 15.0, 11.0)]);
    bones(scene, 0.0, y, [14.0 * size, 9.5], 0.0);
}
