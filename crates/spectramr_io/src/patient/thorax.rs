//! The analytic chest from the diaphragm to the root of the neck: lungs over domed diaphragms, a heart of four chambers in
//! its oblique place, the great vessels and airways, and a chest wall that narrows upwards. A slice is axial, at the
//! height of the heart. The patient lies on the back with the arms up. Breathing lowers the diaphragm and carries the
//! heart; the heartbeat moves the chambers. Every shape and size is an assumption unless its file says otherwise.

use super::body::*;
use super::chest_heart::{self, Heart};
use super::chest_vessels::{self, Vessels};
use super::chest_wall::{Wall, above};
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::FOLLOWS;
use super::rows::Anatomy;
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Phase, Spec, detail, relaxation};
use crate::core::error::Result;

pub struct Thorax {
    pub(super) wall: Wall,
    pub(super) heart: Heart,
    pub(super) vessels: Vessels,
}

pub(super) const ANATOMY: Anatomy = Anatomy {
    name: "thorax",
    fields: (relaxation::FIELDS.0, relaxation::KNEE_FIELD),
    slice_mm: 8.0,
    z_limit: 160.0,
    adc_known: true,
    moves: (true, true),
    build: |d, s, r, _, p, h| Ok(Anat::Thorax(build(d, s, r, p, h.0)?)),
};

/// The lowest and the highest point of the lungs, mm.
const FLOOR: f64 = -128.0;
const APEX: f64 = 138.0;
const DIAPHRAGM: f64 = 3.0;
/// The lower border of the lungs in a body at the middle of the chest, and how much lower it is per mm to the back.
const BORDER: [f64; 2] = [-125.0, 0.25];
/// Thickness of the tissue between a lung and the ribs.
const PLEURA: f64 = 1.5;
/// Domes of the diaphragm: right, left, and the middle under the heart.
const DOMES: [([f64; 3], [f64; 3]); 3] = [
    ([-60.0, 4.0, -150.0], [74.0, 84.0, 94.0]),
    ([60.0, 4.0, -158.0], [72.0, 82.0, 94.0]),
    ([8.0, -14.0, -146.0], [78.0, 66.0, 90.0]),
];

/// Above the lower end of the lungs.
pub(super) fn floor(wall: &Wall) -> Con {
    if !wall.joined {
        return above(FLOOR);
    }
    Con::Plane {
        n: [0.0, -BORDER[1], -1.0],
        d: -BORDER[0],
    }
}

/// One of the lungs without what lies in it: `side` -1 on the patient's right.
pub(super) fn lung(wall: &Wall, side: f64) -> Vec<Con> {
    let c = wall.at(side * 62.0, 6.0, -20.0);
    let a = [96.0 * wall.size, 112.0 * wall.size, APEX + 20.0];
    vec![wall.cage(-PLEURA), floor(wall), solid(c, a)]
}

fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    phase: Phase,
    spec: &Spec,
) -> Result<Thorax> {
    let size = dr.range(0.94, 1.06);
    let fat = dr.range(8.0, 20.0);
    let breath = Breath::new(dr.range(6.0, 15.0), phase);
    let gas = dr.range(-0.4, 0.1);
    let wall = Wall {
        size,
        lift: breath.lift(),
        fat,
        joined: detail::has(spec, detail::JOINED),
    };
    wall.draw(scene);
    let free = mask(&[FAT]);
    for side in [-1.0, 1.0] {
        scene.paint(LUNG, free, lung(&wall, side));
    }
    // The mediastinum: a plate between the lungs, wider around the arch of the aorta.
    let lungs = mask(&[LUNG]);
    let plate = solid(wall.at(-1.0, 6.0, 20.0), [13.0, 130.0, 400.0]);
    scene.paint(FAT, lungs, vec![wall.cage(0.0), plate]);
    let upper = solid(wall.at(0.0, 0.0, 96.0), [44.0, 46.0, 52.0]);
    scene.paint(FAT, lungs, vec![wall.cage(0.0), upper]);

    let down = breath.carry([0.0; 3], 1.0)[2];
    let domes = DOMES.map(|([x, y, z], a)| (wall.at(x, y, z + down), a));
    let above_belly = free | lungs;
    for (c, a) in domes {
        let sheet = solid(c, a.map(|v| v + DIAPHRAGM));
        scene.paint(MUSCLE, above_belly, vec![wall.cage(0.0), sheet]);
    }
    for (c, a) in domes {
        scene.paint(FAT, mask(&[MUSCLE]), vec![wall.cage(0.0), solid(c, a)]);
    }
    if !wall.joined {
        belly(scene, &wall, down, gas, &domes);
    }
    wall.spine(scene);
    if wall.joined {
        // One tissue, which marks where the abdomen puts its organs.
        for (c, a) in domes {
            scene.paint(LIVER, free, vec![wall.cage(0.0), solid(c, a)]);
        }
    }

    let sunk = -FOLLOWS * down;
    let aorta = chest_vessels::aorta(&wall, sunk);
    let trunk = chest_vessels::root_of_lung_artery(&wall, sunk);
    let heart = chest_heart::draw(
        dr,
        scene,
        record,
        |[x, y, z]| wall.at(x, y, z - sunk),
        phase.beat,
        [aorta[0], trunk],
    );
    let vessels = chest_vessels::draw(scene, record, &wall, sunk, &aorta);

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    let tops = [domes[0], domes[1]].map(|(c, a)| c[2] + a[2]);
    put(record, "diaphragm_top_mm", floats(&tops));
    Ok(Thorax {
        wall,
        heart,
        vessels,
    })
}

/// Liver, stomach and spleen under the diaphragm.
fn belly(scene: &mut Scene, wall: &Wall, down: f64, gas: f64, domes: &[([f64; 3], [f64; 3]); 3]) {
    let free = mask(&[FAT]);
    let cage = wall.cage(0.0);
    let (c, a) = domes[0];
    scene.paint(LIVER, free, vec![cage, solid(c, a)]);
    let (c, a) = domes[2];
    let left = solid(c, a.map(|v| v - 2.0));
    scene.paint(
        LIVER,
        free,
        vec![
            cage,
            left,
            solid(wall.at(-10.0, -30.0, -150.0 + down), [62.0, 50.0, 92.0]),
        ],
    );
    let (c, a) = domes[1];
    let dome = solid(c, a.map(|v| v - 1.0));
    let spleen = solid(wall.at(96.0, 38.0, -128.0 + down), [22.0, 34.0, 44.0]);
    scene.paint(SPLEEN, free, vec![cage, dome, spleen]);
    let at = wall.at(58.0, -14.0, -124.0 + down);
    let r = [36.0, 40.0, 46.0];
    scene.paint(BOWEL, free, vec![cage, dome, solid(at, r)]);
    let inner = solid(at, r.map(|v| v - 4.0));
    let level = anterior(at[1] + gas * r[1]);
    scene.paint(GAS, mask(&[BOWEL]), vec![dome, inner, level]);
}
