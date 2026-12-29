//! The atria, the four valves and the coronary arteries of a heart, above and around the ventricles of
//! `super::heart`. The plane of the valves lies [`PLANE`] of the way up the left ventricle: its cavity above that plane
//! is part of the left atrium when the atria are drawn. Places and shapes are assumptions, volumes and lumens are not.

use super::Spec;
use super::body::*;
use super::detail::{self, ATRIA, CORONARIES, VALVES};
use super::draw::{Draws, Rec, Record, floats, put};
use super::parts::VALVE;
use super::shape::{Con, Scene, mask};
use super::tissue::{FAT, MUSCLE};
use super::values::CLIP;
use std::f64::consts::{PI, TAU};

/// The ventricles that the parts are fitted to, mm.
pub(super) struct Frame {
    /// The centre of the left ventricle, and those of the right one.
    pub left: [f64; 3],
    pub right: [f64; 3],
    /// Semi-axes of the cavities and of everything within the walls.
    pub cavity: [f64; 3],
    pub wall: [f64; 3],
    pub right_cavity: [f64; 3],
    pub right_wall: [f64; 3],
    pub beat: f64,
}

/// The valves' plane over the half-length of the cavity.
const PLANE: f64 = 0.6;
/// Thickness of the wall of an atrium and half that of a closed valve, mm.
const THIN: f64 = 2.0;
const LEAFLET: f64 = 1.0;
/// How far the centre of an atrium lies above the plane, over its half-height.
const ABOVE: f64 = 0.6;
/// `(name, centre from the left ventricle's, shape, least and largest volume in ml, their spread)`: the means of men and
/// women in Kawel-Boehm 2020 (10.1186/s12968-020-00683-3), tables 14 (biplane) and 17 (Simpson).
pub(super) type Atrium = (&'static str, [f64; 2], [f64; 3], [f64; 2], f64);
pub(super) const CHAMBERS: [Atrium; 2] = [
    (
        "left_atrium",
        [4.0, 16.0],
        [24.0, 17.0, 20.0],
        [23.5, 68.0],
        0.28,
    ),
    (
        "right_atrium",
        [-52.0, 12.0],
        [19.0, 22.0, 21.0],
        [40.5, 83.0],
        0.23,
    ),
];
/// `(name, centre from the left ventricle's, radius, length)` of the roots of the great arteries. The ring of the aorta is
/// 23 and 20 mm wide in men and women (table 42 of the same); the other numbers are assumptions.
const ROOTS: [(&str, [f64; 2], f64, f64); 2] = [
    ("aorta", [-10.0, -20.0], 10.75, 70.0),
    ("pulmonary_trunk", [-34.0, -30.0], 11.5, 45.0),
];
/// Lumens in mm of normal arteries: main stem, LAD at its origin and end, circumflex and right artery with a dominant right
/// one (Dodge 1992, 10.1161/01.cir.86.1.232). The posterior branch takes the end of the LAD.
const STEM: f64 = 4.5;
const LAD: [f64; 2] = [3.7, 1.9];
const CIRCUMFLEX: [f64; 2] = [3.4, 1.9];
const RIGHT: [f64; 2] = [3.9, 1.9];
/// Length of a piece of an artery along its course, mm; pieces overlap by half.
const PIECE: f64 = 6.0;

/// Between the heights `low` and `high`.
fn layer(low: f64, high: f64) -> Con {
    solid(
        [0.0, 0.0, 0.5 * (low + high)],
        [1e9, 1e9, 0.5 * (high - low)],
    )
}

pub(super) fn draw(scene: &mut Scene, record: &mut Record, spec: &Spec, f: &Frame) {
    let plane = f.left[2] + PLANE * f.cavity[2];
    let soft = mask(&[FAT, LUNG, LIVER]);
    if detail::has(spec, ATRIA) {
        roots(scene, f, plane, soft);
        atria(scene, record, spec, f, plane, soft);
    }
    if detail::has(spec, VALVES) {
        valves(scene, record, f, plane);
    }
    if detail::has(spec, CORONARIES) {
        coronaries(scene, record, f, plane - 3.0);
    }
}

fn roots(scene: &mut Scene, f: &Frame, plane: f64, soft: u64) {
    for (_, [x, y], r, length) in ROOTS {
        let at = |r: f64| column(f.left[0] + x, f.left[1] + y, r, r);
        let along = layer(plane, plane + length);
        scene.paint(MUSCLE, soft, vec![at(r + 1.5), along]);
        scene.paint(BLOOD, mask(&[MUSCLE, MYOCARDIUM]), vec![at(r), along]);
    }
}

fn atria(scene: &mut Scene, record: &mut Record, spec: &Spec, f: &Frame, plane: f64, soft: u64) {
    let mut draws = Draws::own(spec.seed, detail::DRAWS + 2);
    let mut said = Record::new();
    // An atrium is smallest when its ventricle is full.
    let filled = f.beat.clamp(0.0, 1.0);
    let kept = (2.0 + 3.0 * ABOVE - ABOVE.powi(3)) / 4.0;
    let mut bodies = Vec::new();
    for (name, [x, y], shape, [least, most], cv) in CHAMBERS {
        let size = 1.0 + cv * draws.normal().clamp(-CLIP, CLIP);
        let ml = size * (least + filled * (most - least));
        let own = 4.0 / 3.0 * PI * shape.iter().product::<f64>() * kept * 1e-3;
        let a = shape.map(|v| v * (ml / own).cbrt());
        let c = [f.left[0] + x, f.left[1] + y, plane + ABOVE * a[2]];
        let mut one = Record::new();
        put(&mut one, "centre_mm", floats(&c));
        put(&mut one, "semi_axes_mm", floats(&a));
        put(&mut one, "volume_ml", Rec::F(ml));
        put(&mut said, name, Rec::M(one));
        bodies.push((c, a));
    }
    let above = layer(plane, plane + 1e3);
    for (c, a) in &bodies {
        let shell = solid(*c, a.map(|v| v + THIN));
        scene.paint(MYOCARDIUM, soft, vec![shell, above]);
    }
    for (c, a) in &bodies {
        scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![solid(*c, *a), above]);
    }
    // The septum between the two.
    let [(lc, la), (rc, ra)] = [bodies[0], bodies[1]];
    let both = vec![
        solid(lc, la.map(|v| v + 0.5 * THIN)),
        solid(rc, ra.map(|v| v + 0.5 * THIN)),
        above,
    ];
    scene.paint(MYOCARDIUM, mask(&[BLOOD]), both);
    put(record, "atria", Rec::M(said));
}

fn valves(scene: &mut Scene, record: &mut Record, f: &Frame, plane: f64) {
    let flat = layer(plane - LEAFLET, plane + LEAFLET);
    let ring = |a: [f64; 3], c: [f64; 3]| (1.0 - ((plane - c[2]) / a[2]).powi(2)).max(0.0).sqrt();
    let blood = mask(&[BLOOD]);
    let (left, right) = (ring(f.cavity, f.left), ring(f.right_cavity, f.right));
    let within = |c: [f64; 3], a: [f64; 3], k: f64| column(c[0], c[1], a[0] * k, a[1] * k);
    let septum = outside(
        [f.left[0], f.left[1], 0.0],
        [f.wall[0] * left, f.wall[1] * left, 1e9],
    );
    let mitral = within(f.left, f.cavity, left);
    let tricuspid = within(f.right, f.right_cavity, right);
    scene.paint(VALVE, blood, vec![mitral, flat]);
    scene.paint(VALVE, blood, vec![tricuspid, septum, flat]);
    let mut said = Record::new();
    put(&mut said, "plane_mm", Rec::F(plane));
    let width = 2.0 * left * f.cavity[0];
    put(&mut said, "mitral_mm", Rec::F(width));
    let width = 2.0 * right * f.right_cavity[1];
    put(&mut said, "tricuspid_mm", Rec::F(width));
    // The valves of the arteries lie in their roots.
    for ((_, [x, y], r, _), valve) in ROOTS.into_iter().zip(["aortic_mm", "pulmonary_mm"]) {
        let up = layer(plane + 6.0 - LEAFLET, plane + 6.0 + LEAFLET);
        let root = column(f.left[0] + x, f.left[1] + y, r, r);
        scene.paint(VALVE, blood, vec![root, up]);
        put(&mut said, valve, Rec::F(2.0 * r));
    }
    put(&mut said, "state", Rec::S("closed at every phase".into()));
    put(record, "valves", Rec::M(said));
}

/// A course sampled at `n` points of `at`, whose lumen narrows from `d[0]` to `d[1]`.
fn vessel(scene: &mut Scene, n: usize, d: [f64; 2], at: impl Fn(f64) -> [f64; 3]) {
    let over = mask(&[FAT, LUNG, LIVER, MYOCARDIUM]);
    for i in 0..n {
        let (t, step) = ((i as f64 + 0.5) / n as f64, 0.5 / n as f64);
        let r = 0.5 * (d[0] + t * (d[1] - d[0]));
        let (p, q, c) = (at(t - step), at(t + step), at(t));
        let (along, up) = ((q[0] - p[0]).hypot(q[1] - p[1]), (q[2] - p[2]).abs());
        // Half as long again as its share of the course, so the pieces join.
        let a = [r.max(0.75 * along), r, r.max(0.75 * up)];
        let rot = (q[1] - p[1]).atan2(q[0] - p[0]);
        scene.paint(BLOOD, over, vec![Con::In { c, a, rot }]);
    }
}

fn coronaries(scene: &mut Scene, record: &mut Record, f: &Frame, groove: f64) {
    // On the outer wall of a ventricle at the angle `deg` and the height `z`, `off` mm outside it.
    let on = |c: [f64; 3], a: [f64; 3], deg: f64, z: f64, off: f64| {
        let k = (1.0 - ((z - c[2]) / a[2]).powi(2)).max(0.0).sqrt();
        let (sn, cs) = deg.to_radians().sin_cos();
        [
            c[0] + (k * a[0] + off) * cs,
            c[1] + (k * a[1] + off) * sn,
            z,
        ]
    };
    let mix = |t: f64, from: f64, to: f64| from + t * (to - from);
    let end = f.left[2] - 0.85 * f.wall[2];
    let low = |t: f64| mix(t, groove, end);
    let count = |mm: f64| (mm / PIECE).ceil().max(4.0) as usize;
    let long = count(groove - end);
    let [lx, ly] = [f.left[0] + ROOTS[0].1[0], f.left[1] + ROOTS[0].1[1]];
    let origin = on(f.left, f.wall, -88.0, groove, 2.0);
    vessel(scene, 4, [STEM; 2], |t| {
        [mix(t, lx, origin[0]), mix(t, ly, origin[1]), groove]
    });
    vessel(scene, long, LAD, |t| on(f.left, f.wall, -88.0, low(t), 2.0));
    let round = count(TAU * f.wall[0] * 128.0 / 360.0);
    vessel(scene, round, CIRCUMFLEX, |t| {
        on(f.left, f.wall, mix(t, -88.0, 40.0), groove, 2.0)
    });
    let right = count(TAU * f.right_wall[0] * 230.0 / 360.0);
    vessel(scene, right, RIGHT, |t| {
        on(f.right, f.right_wall, mix(t, -70.0, -300.0), groove, 2.0)
    });
    vessel(scene, long, [RIGHT[1]; 2], |t| {
        on(f.left, f.wall, 92.0, low(t), 2.0)
    });
    let mut said = Record::new();
    for (name, d) in [
        ("left_main", [STEM; 2]),
        ("left_anterior_descending", LAD),
        ("circumflex", CIRCUMFLEX),
        ("right", RIGHT),
        ("posterior_descending", [RIGHT[1]; 2]),
    ] {
        put(&mut said, name, floats(&d));
    }
    put(record, "coronary_lumen_mm", Rec::M(said));
}
