//! The analytic pregnancy: an axial slice of the mother through the head of a fetus of 24 to 36
//! weeks that sits head down, facing her side. Its volumes are those of its week (`super::fetal_growth`). The womb
//! follows the mother's breathing; the fetus does not move by itself.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::spine;
use super::organs::*;
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Phase, Spec, detail, fetal_growth, fetal_organs};
use std::f64::consts::TAU;

/// Share of the liver's excursion that the womb follows.
const FOLLOWS: f64 = 0.4;
/// Thickness of the wall of the womb, and of the scalp and skull over the brain, mm.
const WALL: f64 = 7.0;
const SCALP: f64 = 5.5;

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    phase: Phase,
    spec: &Spec,
) -> Anat {
    let size = dr.range(0.95, 1.05);
    let fat = dr.range(10.0, 22.0);
    let weeks = dr.range(24.0, 36.0);
    let front = dr.unit() < 0.5;
    let shift = dr.range(-18.0, 18.0);
    let face = dr.side();
    let turn = dr.range(0.0, TAU);
    let breath = Breath::new(dr.range(5.0, 11.0), phase);

    let grown = (weeks - 24.0) / 12.0;
    let inner = fetal_growth::womb(weeks, grown);
    let womb = inner.map(|v| v + WALL);
    let semi = [152.0 * size + fat, 122.0 * size + fat];
    // The womb lies on the great vessels, and the belly gives way in front of it.
    let back = 78.0 * size - 38.0;
    let room = back + semi[1] - fat - 7.0;
    let belly = (2.0 * womb[1] + 2.0 - room).max(0.0);
    let cavity = trunk(scene, semi, fat, 7.0, breath.lift() + belly);
    let free = mask(&[FAT]);
    spine(scene, 78.0 * size);
    for x in [-36.0, 36.0] {
        scene.paint(
            MUSCLE,
            free,
            vec![cavity, column(x, 72.0 * size, 13.0, 17.0)],
        );
    }
    let mut vessels = Record::new();
    for (name, x, r) in [("aorta", 11.0, 8.5), ("vena_cava", -13.0, 9.0)] {
        let y = 78.0 * size - 28.0;
        scene.paint(BLOOD, free, vec![column(x, y, r, r)]);
        put(&mut vessels, name, floats(&[x, y, r]));
    }
    for x in [-112.0, 112.0] {
        let gut = solid([x * size, 44.0, 10.0], [24.0, 26.0, 60.0]);
        scene.paint(BOWEL, free, vec![cavity, gut]);
    }

    // The womb, its fluid and the placenta. The fetal head lies in its lower half, at the reference height.
    let mut c = breath.carry([0.0, back - womb[1], 0.58 * inner[2]], FOLLOWS);
    c[1] -= breath.lift();
    let over = mask(&[FAT, BOWEL]);
    scene.paint(MYOMETRIUM, over, vec![cavity, solid(c, womb)]);
    let within = solid(c, inner);
    let muscle = mask(&[MYOMETRIUM]);
    scene.paint(AMNIOTIC, muscle, vec![cavity, within]);
    let fluid = mask(&[AMNIOTIC]);
    let away = if front { 1.0 } else { -1.0 };
    let (disc, thick) = fetal_growth::placenta(c, inner, away, weeks);
    scene.paint(PLACENTA, fluid, disc);

    // Head: scalp, skull, fluid, folded cortex, white matter, deep grey matter and ventricles.
    let brain = [
        38.0 + 14.0 * grown,
        28.0 + 11.0 * grown,
        30.0 + 12.0 * grown,
    ];
    let head = [
        c[0] + 0.25 * shift,
        c[1] + 0.165 * away * inner[1],
        c[2] - 0.58 * inner[2],
    ];
    let shell = |d: f64| vec![solid(head, brain.map(|v| v + d))];
    let womb_in = mask(&[AMNIOTIC, PLACENTA]);
    let body = fetal_growth::body(head, brain.map(|v| v + SCALP), face, weeks);
    for part in &body.parts {
        scene.paint(FETAL_BODY, womb_in, vec![within, *part]);
    }
    let bones = mask(&[FETAL_BODY]);
    for bone in &body.bones {
        scene.paint(BONE, bones, vec![*bone]);
    }
    let womb_all = womb_in | bones | mask(&[BONE]);
    scene.paint(FETAL_BODY, womb_all, vec![within, shell(SCALP)[0]]);
    scene.paint(BONE, bones, shell(3.5));
    scene.paint(CSF, mask(&[BONE]), shell(2.3));
    let folds = |d: f64, depth: f64| Con::Folded {
        c: head,
        a: brain.map(|v| v - d),
        depth,
        count: 11.0,
        phase: turn,
        sharp: 3.0,
    };
    // The brain is smooth at 24 weeks and folds until birth.
    let depth = 0.02 + 0.14 * grown;
    scene.paint(FETAL_GREY, mask(&[CSF]), vec![folds(0.0, depth)]);
    let grey = mask(&[FETAL_GREY]);
    let white = mask(&[FETAL_WHITE]);
    scene.paint(FETAL_WHITE, grey, vec![folds(2.4, depth)]);
    let gap = column(head[0], head[1], brain[0] + 1.0, 0.8);
    scene.paint(CSF, grey | white, vec![gap, solid(head, brain)]);
    for s in [-1.0, 1.0] {
        let at = |x: f64, y: f64| {
            [
                head[0] + face * x * brain[0],
                head[1] + s * y * brain[1],
                head[2],
            ]
        };
        let deep = [0.27 * brain[0], 0.2 * brain[1], 0.3 * brain[2]];
        let near = grey | white | mask(&[CSF]);
        scene.paint(FETAL_GREY, near, vec![solid(at(0.05, 0.24), deep)]);
        for (x, y, a, rot) in [
            (0.42, 0.22, [0.15, 0.09], 0.5),
            (-0.45, 0.33, [0.24, 0.13], -0.35),
        ] {
            let horn = Con::In {
                c: at(x, y),
                a: [a[0] * brain[0], a[1] * brain[1], 0.35 * brain[2]],
                rot: rot * s * face,
            };
            scene.paint(CSF, near, vec![horn]);
        }
    }

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "gestational_weeks", Rec::F(weeks));
    put(record, "uterus_centre_mm", floats(&c));
    put(record, "fetal_head_centre_mm", floats(&head));
    put(record, "fetal_brain_axes_mm", floats(&brain));
    let wall = if front { "anterior" } else { "posterior" };
    put(record, "placenta", Rec::S(wall.into()));
    put(record, "placenta_thickness_mm", Rec::F(thick));
    let held = fetal_growth::volumes(weeks).map(|(k, v)| (k.to_owned(), Rec::F(v)));
    put(record, "womb_ml", Rec::M(held.into()));
    if detail::has(spec, detail::FETAL_ORGANS) {
        fetal_organs::draw(scene, record, body.trunk, (face, weeks));
    }
    put(record, "vessels", Rec::M(vessels));
    Anat::Fetus
}
