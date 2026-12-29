//! The finer structures of a head: the air of the skull base for the field it makes, and the hippocampi with
//! the temporal horns. Positions and sizes are assumptions of the order of an adult head, in mm from
//! the centre of the reference slice, before the size of the head.

use super::Spec;
use super::body::{GAS, solid};
use super::brain::{Ell, INTRACRANIAL, ell};
use super::detail::{self, HIPPOCAMPUS, SINUSES};
use super::draw::{Draws, Rec, Record, floats, put};
use super::shape::{Scene, mask};
use super::tissue::*;
use std::f64::consts::PI;

/// How far below or above the reference slice a head with its skull base may be cut, mm.
const REACH: f64 = 100.0;
/// The height of the middle of the hippocampi, mm: under the thalami, which end 12 mm below the reference slice.
/// An assumption.
const HIPPOCAMPUS_Z: f64 = -21.0;
/// Bone around a cavity.
const WALL: f64 = 1.5;

/// `(name, centre, semi-axes)` of the air on the right side of the head; a centre off the midline has a
/// mirror image on the left.
const AIR: [(&str, [f64; 3], [f64; 3]); 6] = [
    ("frontal_sinus", [11.0, -80.0, -30.0], [9.0, 5.0, 11.0]),
    ("ethmoid", [8.0, -62.0, -51.0], [5.5, 17.0, 10.0]),
    ("sphenoid", [0.0, -31.0, -53.0], [13.0, 11.0, 9.0]),
    ("maxillary_sinus", [29.0, -58.0, -74.0], [12.0, 15.0, 16.0]),
    ("ear_canal", [62.0, 4.0, -55.0], [16.0, 3.5, 3.5]),
    ("mastoid", [52.0, 22.0, -58.0], [8.0, 11.0, 13.0]),
];

/// The face, the neck and the bone under the brain.
pub(super) fn face(scene: &mut Scene, [sx, sy]: [f64; 2]) {
    let at = |c: [f64; 3]| [c[0] * sx, c[1] * sy, c[2]];
    let outside = mask(&[BACKGROUND]);
    let brain = mask(&INTRACRANIAL);
    for (c, a) in [
        ([0.0, -42.0, -76.0], [60.0, 62.0, 50.0]),
        ([0.0, 16.0, -140.0], [58.0, 64.0, 90.0]),
    ] {
        scene.paint(FAT, outside, vec![solid(at(c), a)]);
        let inner = a.map(|v| v - 5.0);
        scene.paint(MUSCLE, mask(&[FAT]), vec![solid(at(c), inner)]);
    }
    // The orbits and the nose lie where the ellipsoid of the skull would hold brain.
    let face = [0.0, -70.0, -72.0];
    let over = brain | mask(&[FAT, MUSCLE]);
    scene.paint(BONE, over, vec![solid(at(face), [46.0, 44.0, 44.0])]);
    scene.paint(
        MUSCLE,
        mask(&[BONE]),
        vec![solid(at(face), [43.0, 41.0, 41.0])],
    );
}

/// The air of the skull base, in a head that has its [`face`].
pub(super) fn air(scene: &mut Scene, record: &mut Record, seed: u64, [sx, sy]: [f64; 2]) {
    let at = |c: [f64; 3]| [c[0] * sx, c[1] * sy, c[2]];
    let brain = mask(&INTRACRANIAL);
    let mut draws = Draws::own(seed, detail::DRAWS);
    let mut total = Record::new();
    let solid_tissue = brain | mask(&[FAT, MUSCLE, BONE]);
    for (name, c, a) in AIR {
        let size = draws.range(0.8, 1.2);
        let sides: &[f64] = if c[0] == 0.0 { &[1.0] } else { &[-1.0, 1.0] };
        let a = a.map(|v| v * size);
        for side in sides {
            let c = at([side * c[0], c[1], c[2]]);
            let shell = a.map(|v| v + WALL);
            scene.paint(BONE, solid_tissue, vec![solid(c, shell)]);
            scene.paint(GAS, mask(&[BONE]), vec![solid(c, a)]);
        }
        let volume = 4.0 / 3.0 * PI * a[0] * a[1] * a[2] * sides.len() as f64;
        put(&mut total, name, Rec::F(volume * 1e-3));
    }
    put(record, "air_ml", Rec::M(total));
}

/// The hippocampi, `left` of their healthy volume, under temporal horns `vent` wide.
pub(super) fn hippocampi(
    scene: &mut Scene,
    record: &mut Record,
    spec: &Spec,
    ([sx, sy], vent, left, g): ([f64; 2], f64, [f64; 2], f64),
) -> [Ell; 2] {
    let mut draws = Draws::own(spec.seed, detail::DRAWS + 1);
    let size = draws.range(0.93, 1.07);
    let healthy = [6.0 * g, 19.0 * g, 7.0].map(|v| v * size);
    let bodies = [(-1.0, left[0]), (1.0, left[1])].map(|(side, left): (f64, f64)| {
        let a = healthy.map(|v| v * left.cbrt());
        let c = [side * 27.0 * sx, 0.0, HIPPOCAMPUS_Z];
        let horn = ell(
            c[0] + side * 4.0 * g,
            c[1] - g,
            c[2] + 3.0,
            [healthy[0] + 0.5 * vent * g, 16.0 * sy, 5.0 + 1.5 * vent],
            side * 8.0,
        );
        scene.paint(VENTRICLE, mask(&[WHITE, CORTEX]), vec![horn.inside()]);
        let body = ell(c[0], c[1], c[2], a, side * 8.0);
        scene.paint(DEEP, mask(&[WHITE, CORTEX, VENTRICLE]), vec![body.inside()]);
        body
    });
    put(
        record,
        "hippocampus_centre_mm",
        floats(&[27.0 * sx, 0.0, HIPPOCAMPUS_Z]),
    );
    let volume = |b: &Ell| 4.0 / 3.0 * PI * b.a[0] * b.a[1] * b.a[2];
    let small = bodies.iter().map(volume).fold(f64::INFINITY, f64::min);
    put(record, "hippocampus_mm3", Rec::F(small));
    put(record, "hippocampus_left", Rec::F(left[0].min(left[1])));
    bodies
}

/// How far the slices of `spec` go from the reference one; `plain` without a skull base. Other anatomies share a detail's name.
pub(super) fn reach(spec: &Spec, anatomy: &str, plain: f64) -> f64 {
    match anatomy == "brain" && (wants_air(spec) || detail::has(spec, detail::TRUE_SHAPE)) {
        true => REACH,
        false => plain,
    }
}

pub(super) fn wants_air(spec: &Spec) -> bool {
    detail::has(spec, SINUSES)
}

pub(super) fn wants_hippocampi(spec: &Spec) -> bool {
    detail::has(spec, HIPPOCAMPUS)
}
