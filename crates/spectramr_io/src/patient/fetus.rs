//! The analytic pregnancy: an axial slice of the mother through the head of a fetus of 24 to 36
//! weeks, which lies across it. The womb follows the mother's breathing; the fetus does not move by
//! itself.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::spine;
use super::organs::*;
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Phase, Spec, detail, fetal_organs};
use std::f64::consts::TAU;

/// Share of the liver's excursion that the womb follows.
const FOLLOWS: f64 = 0.4;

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

    let semi = [152.0 * size + fat, 122.0 * size + fat];
    let cavity = trunk(scene, semi, fat, 7.0, breath.lift());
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

    // The womb, its fluid, and the placenta as the crescent between two ellipsoids.
    let grown = (weeks - 24.0) / 12.0;
    let womb = [
        104.0 + 12.0 * grown,
        70.0 + 8.0 * grown,
        135.0 + 20.0 * grown,
    ];
    let mut c = breath.carry([0.0, -30.0, 10.0], FOLLOWS);
    c[1] -= breath.lift();
    let over = mask(&[FAT, BOWEL]);
    scene.paint(MYOMETRIUM, over, vec![cavity, solid(c, womb)]);
    let inner = womb.map(|v| v - 7.0);
    let within = solid(c, inner);
    let muscle = mask(&[MYOMETRIUM]);
    scene.paint(AMNIOTIC, muscle, vec![cavity, within]);
    let fluid = mask(&[AMNIOTIC]);
    let away = if front { 1.0 } else { -1.0 };
    let thick = 24.0 + 6.0 * grown;
    let rest = outside(
        [c[0], c[1] + away * thick, c[2]],
        [inner[0] + 6.0, inner[1], inner[2] + 6.0],
    );
    scene.paint(PLACENTA, fluid, vec![within, rest]);

    // Head: scalp, skull, fluid, folded cortex, white matter, deep grey matter and ventricles.
    let brain = [
        38.0 + 14.0 * grown,
        28.0 + 11.0 * grown,
        30.0 + 12.0 * grown,
    ];
    let head = [c[0] + shift, c[1] + away * 8.0, c[2] - 10.0];
    let shell = |d: f64| vec![solid(head, brain.map(|v| v + d))];
    let womb_in = mask(&[AMNIOTIC, PLACENTA]);
    let trunk_c = [head[0] - 6.0 * face, head[1], head[2] + 58.0 + 26.0 * grown];
    let trunk_a = [
        32.0 + 14.0 * grown,
        28.0 + 11.0 * grown,
        52.0 + 16.0 * grown,
    ];
    let torso = solid(trunk_c, trunk_a);
    scene.paint(FETAL_BODY, womb_in, vec![within, torso]);
    let limb = [head[0] + face * (brain[0] + 17.0), head[1] + 6.0];
    let arm = [limb[0], limb[1], head[2] + 14.0];
    scene.paint(
        FETAL_BODY,
        fluid,
        vec![within, solid(arm, [7.0, 8.0, 30.0])],
    );
    let bones = mask(&[FETAL_BODY]);
    scene.paint(BONE, bones, vec![solid(arm, [2.0, 2.0, 26.0])]);
    let womb_all = womb_in | bones | mask(&[BONE]);
    scene.paint(FETAL_BODY, womb_all, vec![within, shell(5.5)[0]]);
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
    if detail::has(spec, detail::FETAL_ORGANS) {
        fetal_organs::draw(scene, record, (trunk_c, trunk_a), (face, weeks));
    }
    put(record, "vessels", Rec::M(vessels));
    Anat::Fetus
}
