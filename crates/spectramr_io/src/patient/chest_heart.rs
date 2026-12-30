//! The heart of a chest, in its oblique place: four chambers in their walls, cut at the plane of the valves. It works as
//! the heart of `super::heart` does: the same shrinking of the cavity, a wall that keeps its volume, and atria that
//! fill while the ventricles empty. Places and shapes are assumptions.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::{EJECTION, outer};
use super::heart_parts::CHAMBERS;
use super::parts::VALVE;
use super::shape::{Con, Scene, frame, mask};
use super::tissue::*;
use std::f64::consts::PI;

/// From the base to the apex, from the left ventricle to the right one, and their cross product.
const LONG: [f64; 3] = [0.698_569_4, -0.548_876_0, -0.459_059_9];
const ACROSS: [f64; 3] = [-0.614_065_2, -0.789_202_1, 0.009_164_3];
/// Middle of the left ventricle, and that of the right one from it along [`ACROSS`].
const LEFT: [f64; 3] = [43.5, -16.5, -5.5];
const BESIDE: f64 = 36.0;
/// Half-length of the ventricles and where the valves cut them, mm from the middle; the ring moves to the apex in systole.
const HALF: f64 = 56.0;
const RING: f64 = 0.6;
const DESCENT: f64 = 12.0;
/// Semi-axes of the right cavity across, along the other direction and in length, and its wall, mm.
const RIGHT: [f64; 3] = [27.0, 42.0, 50.0];
const RIGHT_WALL: f64 = 3.5;
const SQUEEZE: f64 = 0.25;
/// Thickness of the wall of an atrium and of a valve.
const THIN: f64 = 2.0;
/// Radii of the openings between the atria and the ventricles, left and right, mm.
const OPENINGS: [f64; 2] = [14.0, 17.0];
/// Centres and shapes of the atria, in the order of [`CHAMBERS`].
const ATRIA: [([f64; 3], [f64; 3]); 2] = [
    ([3.0, 15.0, 21.0], [25.0, 18.0, 23.0]),
    ([-26.0, -12.0, 8.0], [21.0, 25.0, 28.0]),
];

pub struct Heart {
    /// The middle of the heart, the semi-axes of all of it and its turn.
    pub centre: [f64; 3],
    pub axes: [f64; 3],
    pub turn: [f64; 3],
}

fn along(c: [f64; 3], u: [f64; 3], mm: f64) -> [f64; 3] {
    std::array::from_fn(|i| c[i] + mm * u[i])
}

/// On the side of the atria, and on that of the apex, of a plane through `at` across the long axis.
fn up_to(at: [f64; 3]) -> Con {
    Con::Plane {
        n: LONG,
        d: (0..3).map(|i| at[i] * LONG[i]).sum(),
    }
}

fn past(at: [f64; 3]) -> Con {
    Con::Plane {
        n: LONG.map(|v| -v),
        d: -(0..3).map(|i| at[i] * LONG[i]).sum::<f64>(),
    }
}

fn rod(from: [f64; 3], to: [f64; 3], r: f64) -> Con {
    Con::Rod {
        from,
        to,
        radii: [r; 2],
    }
}

/// `at` places a point of the table; `beat` is that of [`super::Phase`]. The aortic and the pulmonary valve lie at the
/// first points of `roots`.
pub(super) fn draw(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    at: impl Fn([f64; 3]) -> [f64; 3],
    beat: f64,
    roots: [[f64; 4]; 2],
) -> Heart {
    let rest = dr.range(22.0, 27.0);
    let wall = dr.range(8.0, 10.5);
    let right = dr.range(0.9, 1.1);
    let turn = {
        let third = [
            LONG[1] * ACROSS[2] - LONG[2] * ACROSS[1],
            LONG[2] * ACROSS[0] - LONG[0] * ACROSS[2],
            LONG[0] * ACROSS[1] - LONG[1] * ACROSS[0],
        ];
        frame(ACROSS, third)
    };
    let turned = |c: [f64; 3], a: [f64; 3]| Con::Turned {
        c,
        a,
        q: turn,
        within: true,
    };
    let endo = rest * (1.0 + (EJECTION - 1.0) * beat);
    let epi = outer(endo, (rest, rest + wall), beat);
    let left = at(LEFT);
    let ring = -RING * HALF + DESCENT * beat;
    let cut = past(along(left, LONG, ring));
    let squeeze = 1.0 - SQUEEZE * beat;
    let hub = along(left, ACROSS, BESIDE);
    let rv = [
        RIGHT[0] * right * squeeze,
        RIGHT[1] * right * squeeze,
        RIGHT[2],
    ];
    let thick = RIGHT_WALL / squeeze;

    let soft = mask(&[FAT, LUNG]);
    let middle = along(at([22.0, -20.0, -1.0]), LONG, 2.0);
    let whole = [58.0 * right.max(1.0), 54.0, 68.0];
    scene.paint(FAT, soft, vec![turned(middle, whole)]);
    // The atria, each at its volume of this moment.
    let mut said = Record::new();
    let rings = [left, hub].map(|c| along(c, LONG, ring));
    let doors = rings.into_iter().zip(OPENINGS);
    for (((c, shape), (name, _, _, [least, most], _)), (to, r)) in
        ATRIA.into_iter().zip(CHAMBERS).zip(doors)
    {
        let ml = least + beat.clamp(0.0, 1.0) * (most - least);
        let own = 4.0 / 3.0 * PI * shape.iter().product::<f64>() * 1e-3;
        let a = shape.map(|v| v * (ml / own).cbrt());
        let c = at(c);
        scene.paint(
            MYOCARDIUM,
            soft | mask(&[BLOOD]),
            vec![solid(c, a.map(|v| v + THIN))],
        );
        scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![solid(c, a)]);
        let over = soft | mask(&[MYOCARDIUM]);
        scene.paint(MYOCARDIUM, over, vec![rod(c, to, r + THIN), up_to(to)]);
        scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![rod(c, to, r), up_to(to)]);
        put(&mut said, name, floats(&c));
    }
    let all = mask(&[FAT, LUNG, MYOCARDIUM, BLOOD]);
    let muscle = mask(&[MYOCARDIUM]);
    let shell = [rv[0] + thick, rv[1] + thick, rv[2] + thick];
    scene.paint(MYOCARDIUM, all, vec![turned(hub, shell), cut]);
    scene.paint(BLOOD, muscle, vec![turned(hub, rv), cut]);
    scene.paint(
        MYOCARDIUM,
        all,
        vec![turned(left, [epi, epi, HALF + wall]), cut],
    );
    let cavity = turned(left, [endo, endo, HALF]);
    scene.paint(BLOOD, muscle, vec![cavity, cut]);
    for s in [-1.0, 1.0] {
        let foot = along(along(left, LONG, 26.0), ACROSS, 0.62 * endo * s);
        let muscle = turned(foot, [4.5, 4.5, 17.0]);
        scene.paint(MYOCARDIUM, mask(&[BLOOD]), vec![muscle, cavity]);
    }
    // Mitral and tricuspid valve, closed: thin discs in the plane of the ring.
    let far = past(along(left, LONG, ring - THIN));
    let near = up_to(along(left, LONG, ring + 0.5));
    for (c, a) in [(left, [endo, endo, HALF]), (hub, rv)] {
        scene.paint(VALVE, mask(&[BLOOD]), vec![turned(c, a), far, near]);
    }
    // The ways out of the ventricles, up to the valves of the arteries.
    let [aortic, pulmonary] = roots.map(|[x, y, z, _]| [x, y, z]);
    let from = along(along(left, LONG, ring + 14.0), ACROSS, 6.0);
    // Far enough across that the way to the valve leaves the septum whole.
    let cone = along(along(hub, LONG, -14.0), ACROSS, 8.0);
    let ways = [(from, aortic, 10.0), (cone, pulmonary, 12.0)];
    for (from, to, r) in ways {
        let wall = rod(from, to, r + 3.0);
        scene.paint(MYOCARDIUM, soft, vec![wall]);
        scene.paint(MYOCARDIUM, all, vec![wall, up_to(along(left, LONG, ring))]);
    }
    for (from, to, r) in ways {
        scene.paint(BLOOD, all | mask(&[VALVE]), vec![rod(from, to, r)]);
    }

    put(record, "lv_centre_mm", floats(&left));
    put(record, "lv_radii_mm", floats(&[endo, epi]));
    put(record, "lv_axis", floats(&LONG));
    put(record, "lv_half_length_mm", Rec::F(HALF));
    put(record, "valve_plane_mm", Rec::F(ring));
    put(record, "rv_centre_mm", floats(&hub));
    put(record, "atria_centre_mm", Rec::M(said));
    Heart {
        centre: middle,
        axes: whole,
        turn,
    }
}
