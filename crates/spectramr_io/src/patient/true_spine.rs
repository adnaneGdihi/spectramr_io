//! The lumbar spine with the detail `true_shape`: a lordosis, a sacrum with a tilt of its own, waisted bodies with hollow
//! end plates and their veins, the long and the yellow ligaments, fat around the sac and a nerve in each foramen. It
//! has the sizes that the plain spine of the seed has. The angles and shapes are assumptions.

use super::before::Before;
use super::body::*;
use super::detail::TRUE_SHAPE;
use super::draw::{Rec, Record, put};
use super::lumbar::{DISCS, Disc, LEVELS, Lumbar, Place, Sizes};
use super::organs::*;
use super::shape::{Con, Scene, mask};
use super::structure::LIGAMENT;
use super::tissue::*;
use super::true_arch;

/// The tilt of each body from T11 to S4, degrees; the end plate of S1 falls to the front.
const TILT: [f64; 11] = [
    13.0, 11.0, 8.0, 3.0, -2.0, -9.0, -23.0, -41.0, -38.0, -24.0, -6.0,
];
/// The height of the bodies and of the disc below each, over those of L3 and L3/L4.
const TALL: [f64; 11] = [0.9, 0.94, 0.97, 1.0, 1.0, 1.0, 0.98, 1.0, 0.85, 0.7, 0.6];
const GAPS: [f64; 10] = [0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.0, 0.16, 0.12, 0.1];
/// Index of L3 and of S1.
const L3: usize = 4;
pub(super) const S1: usize = 7;

/// The centres of the bodies and of the discs below them.
fn curve(s: &Sizes) -> (Vec<Place>, Vec<Place>) {
    let bend = 0.7 + 0.6 * (s.sway - 10.0) / 12.0;
    let tilt = |i: usize| (TILT[i] * bend).to_radians();
    let tall = |i: usize| TALL[i] * s.body;
    let gap = |i: usize| GAPS[i] * s.disc;
    let mut bodies = vec![
        Place {
            at: [-20.0, 0.0],
            rot: 0.0
        };
        TILT.len()
    ];
    bodies[L3].rot = tilt(L3);
    let mut discs = vec![bodies[L3]; GAPS.len()];
    for i in L3..GAPS.len() {
        let mid = 0.5 * (tilt(i) + tilt(i + 1));
        discs[i] = Place {
            at: bodies[i].step(0.0, tall(i) / 2.0),
            rot: mid,
        };
        discs[i].at = discs[i].step(0.0, gap(i) / 2.0);
        let end = Place {
            at: discs[i].step(0.0, gap(i) / 2.0),
            rot: tilt(i + 1),
        };
        bodies[i + 1] = Place {
            at: end.step(0.0, tall(i + 1) / 2.0),
            rot: end.rot,
        };
    }
    for i in (0..L3).rev() {
        let mid = 0.5 * (tilt(i) + tilt(i + 1));
        discs[i] = Place {
            at: bodies[i + 1].step(0.0, -tall(i + 1) / 2.0),
            rot: mid,
        };
        discs[i].at = discs[i].step(0.0, -gap(i) / 2.0);
        let end = Place {
            at: discs[i].step(0.0, -gap(i) / 2.0),
            rot: tilt(i),
        };
        bodies[i] = Place {
            at: end.step(0.0, -tall(i) / 2.0),
            rot: end.rot,
        };
    }
    (bodies, discs)
}

pub(super) fn build(scene: &mut Scene, record: &mut Record, s: &Sizes, before: &Before) -> Lumbar {
    let (mut bodies, mut discs) = curve(s);
    for (i, b) in bodies.iter_mut().enumerate() {
        b.at[0] -= before.slip.at(i as f64);
    }
    for (i, d) in discs.iter_mut().enumerate() {
        d.at[0] -= before.slip.at(i as f64 + 0.5);
    }
    let back = s.depth + 1.5 + s.canal;
    vessels(scene, s, &bodies);
    let conus = canal(scene, s, &bodies, back);
    for (i, p) in bodies.iter().enumerate() {
        vertebra(scene, s, p, i);
    }
    let kept = discs
        .iter()
        .zip(DISCS)
        .enumerate()
        .map(|(i, (q, name))| {
            disc(scene, s, q, 0.5 * GAPS[i] * s.disc);
            Disc {
                place: *q,
                half: 0.5 * GAPS[i] * s.disc,
                name,
            }
        })
        .collect();
    true_arch::nerves(scene, s, &bodies, back);
    for (i, p) in bodies.iter().enumerate().take(S1) {
        true_arch::arch(scene, s, p, back, i);
    }
    put(record, "shape", Rec::S(TRUE_SHAPE.into()));
    put(
        record,
        "sacral_slope_deg",
        Rec::F(-bodies[S1].rot.to_degrees()),
    );
    Lumbar {
        discs: kept,
        bodies: bodies.iter().zip(LEVELS).map(|(b, n)| (n, *b)).collect(),
        depth: s.depth,
        height: s.body,
        width: 23.0 * s.size,
        back,
        sac: [s.canal, s.canal],
        conus,
    }
}

/// Aorta and vena cava in front of the spine; they part at L4.
fn vessels(scene: &mut Scene, s: &Sizes, bodies: &[Place]) {
    let fat = mask(&[FAT, BOWEL]);
    let at = |i: usize, z: f64| {
        let [x, y] = bodies[i].step(-s.depth - 12.0, 0.0);
        [x, y, z]
    };
    for (z, r) in [(9.0, 8.5), (-14.0, 10.0)] {
        for (from, to, radii) in [
            (at(0, z), at(3, z), [r, r]),
            (at(3, z), at(5, 0.6 * z), [r, r]),
            (
                at(5, 0.6 * z),
                at(7, z.signum() * 38.0),
                [0.6 * r, 0.55 * r],
            ),
        ] {
            scene.paint(BLOOD, fat, vec![Con::Rod { from, to, radii }]);
        }
    }
}

/// Fat, the sac down to S2, the cord down to the conus and the roots below it.
fn canal(scene: &mut Scene, s: &Sizes, bodies: &[Place], back: f64) -> [f64; 2] {
    let soft = mask(&[FAT, MUSCLE]);
    let at = |i: usize, along: f64| {
        let [x, y] = bodies[i].step(back + along, 0.0);
        [x, y, 0.0]
    };
    for i in 0..9 {
        let r = s.canal + 3.0 - if i > 7 { 3.0 } else { 0.0 };
        let radii = [r, r];
        scene.paint(
            FAT,
            soft,
            vec![Con::Rod {
                from: at(i, 1.5),
                to: at(i + 1, 1.5),
                radii,
            }],
        );
    }
    for i in 0..8 {
        let taper = |k: usize| if k > 7 { 0.45 } else { 1.0 };
        let radii = [s.canal * taper(i), s.canal * taper(i + 1)];
        let (from, to) = (at(i, 0.0), at(i + 1, 0.0));
        scene.paint(CSF, mask(&[FAT]), vec![Con::Rod { from, to, radii }]);
    }
    // The conus lies near L1 and L2; the roots gather at the back of the sac.
    let end = bodies[2].step(back, s.conus);
    let end = [end[0], end[1], 0.0];
    for (tissue, over, r) in [(CORD_WHITE, CSF, 4.6), (CORD_GREY, CORD_WHITE, 1.9)] {
        for (from, to, radii) in [
            (at(0, -0.4), at(1, -0.4), [r, r]),
            (at(1, -0.4), end, [r, 0.4]),
        ] {
            scene.paint(tissue, mask(&[over]), vec![Con::Rod { from, to, radii }]);
        }
    }
    for i in 1..8 {
        for (along, z, r) in [
            (0.35, 2.6, 0.75),
            (0.35, -2.6, 0.75),
            (0.6, 0.9, 0.7),
            (0.05, 4.8, 0.6),
            (0.05, -4.8, 0.6),
        ] {
            let point = |k: usize| {
                let narrow = if k > 7 { 0.4 } else { 1.0 };
                let [x, y] = bodies[k].step(back + along * s.canal * narrow, 0.0);
                [x, y, z * narrow]
            };
            let rod = Con::Rod {
                from: point(i),
                to: point(i + 1),
                radii: [r, r],
            };
            let below = Con::Half {
                nx: 0.0,
                ny: -1.0,
                d: -(end[1] - 25.0),
            };
            scene.paint(CORD_WHITE, mask(&[CSF]), vec![rod, below]);
        }
    }
    [end[0], end[1]]
}

/// A body with a waist, its marrow and the vein that leaves it at the back; the sacrum narrows downwards.
fn vertebra(scene: &mut Scene, s: &Sizes, p: &Place, i: usize) {
    let low = i.saturating_sub(S1) as f64;
    let width = if i < S1 { 23.0 } else { 46.0 - 9.0 * low } * s.size;
    let depth = s.depth * (1.0 - 0.2 * low);
    let soft = mask(&[FAT, MUSCLE, BLOOD, BOWEL]);
    let half = 0.5 * TALL[i] * s.body;
    let of = |rim: f64, grown: f64| {
        let [up, down] = p.slab(half - rim + grown);
        vec![
            p.solid(0.0, 0.0, 0.0, [depth - rim, 90.0, width - rim]),
            up,
            down,
        ]
    };
    // The long ligaments in front of and behind the bodies.
    scene.paint(LIGAMENT, soft, of(-1.3, 0.4 * s.disc - 1.3));
    let waist = |rim: f64| {
        let hollow = |s: f64| {
            let Con::In { c, a, rot } =
                p.solid(s * (depth + 28.0), 0.0, 0.0, [30.2 + rim, 25.0, 60.0])
            else {
                unreachable!("solid makes an ellipsoid")
            };
            Con::Out { c, a, rot }
        };
        let mut cons = of(rim, 0.0);
        cons.extend([hollow(-1.0), hollow(1.0)]);
        cons
    };
    scene.paint(BONE, soft | mask(&[LIGAMENT]), waist(0.0));
    scene.paint(VERTEBRAL, mask(&[BONE]), waist(1.1));
    if i < S1 {
        let vein = p.solid(0.62 * depth, 0.0, 0.0, [0.42 * depth, 1.3, 5.0]);
        scene.paint(BLOOD, mask(&[VERTEBRAL, BONE]), vec![vein]);
    }
}

/// A disc fills what is left between two bodies and bulges into their end plates.
fn disc(scene: &mut Scene, s: &Sizes, q: &Place, half: f64) {
    let soft = mask(&[FAT, MUSCLE, BLOOD, LIGAMENT]);
    let bony = mask(&[BONE, VERTEBRAL]);
    let lens = |d: f64| vec![q.solid(0.5, 0.0, 0.0, [0.78 * s.depth, half + d, 17.0 * s.size])];
    let [up, down] = q.slab(half + 3.5);
    let ring = q.solid(0.0, 0.0, 0.0, [s.depth + 0.6, 90.0, 23.5 * s.size]);
    if half > 2.0 {
        scene.paint(BONE, bony, lens(2.2));
        scene.paint(ANNULUS, mask(&[BONE]), lens(1.1));
    }
    scene.paint(ANNULUS, soft, vec![ring, up, down]);
    let core = q.solid(1.5, 0.0, 0.0, [0.6 * s.depth, 0.8 * half, 14.0 * s.size]);
    scene.paint(NUCLEUS, mask(&[ANNULUS]), vec![core]);
}
