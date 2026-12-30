//! The frame of a pelvis, shared by both sexes: outline, wall, sacrum, hip bones, the muscles on them, the great
//! vessels and the rectum. Heights are those of the middle of a prostate; `up` lifts them to the slice at 0.

use super::spine::PSOAS;
use super::{P, Pose, above, add, below, bone, limbs, rod};
use crate::patient::body::*;
use crate::patient::draw::Draws;
use crate::patient::organs::{ANNULUS, VERTEBRAL};
use crate::patient::shape::{ANY, Con, Scene, mask};
use crate::patient::tissue::*;

#[derive(Clone, Copy)]
pub struct Frame {
    pub size: f64,
    pub fat: f64,
    /// How far the belly is lifted, mm.
    pub lift: f64,
    /// The height of the reference slice above the middle of a prostate.
    pub up: f64,
    /// Whether an abdomen goes on above.
    pub joined: bool,
}

/// How far below the reference slice of an abdomen the middle of a prostate lies.
pub const BELOW: f64 = 220.0;

/// The centre of the left hip joint.
pub const HIP: P = [96.0, -4.0, 24.0];

/// The size of a pelvis: the first draw of either sex, and of the abdomen for the pelvis below it.
pub fn size(dr: &mut Draws) -> f64 {
    dr.range(0.95, 1.05)
}

impl Frame {
    /// A point of the frame on the side `s` (1 left, -1 right) of the body.
    pub fn at(&self, s: f64, p: P) -> P {
        [s * p[0] * self.size, p[1] * self.size, p[2] - self.up]
    }

    pub fn z(&self, z: f64) -> f64 {
        z - self.up
    }

    /// The trunk `d` mm inside its skin.
    fn shell(&self, d: f64) -> Con {
        Con::Loft {
            c: [0.0, -self.lift / 2.0, self.z(60.0)],
            a: [
                156.0 * self.size + self.fat - d,
                92.0 * self.size + self.fat + self.lift / 2.0 - d,
            ],
            along: [-0.05, -0.03, 0.0, 0.0],
            power: 2.3,
        }
    }

    /// The round lower end of the trunk, between the thighs.
    fn floor(&self) -> Con {
        solid(self.at(1.0, [0.0, 0.0, 170.0]), [235.0, 165.0, 226.0])
    }

    /// The space inside the wall of the belly and the pelvis.
    pub fn cavity(&self) -> Con {
        self.shell(self.fat + 10.0)
    }
}

pub fn draw(scene: &mut Scene, f: &Frame) {
    let floor = f.floor();
    scene.paint(FAT, ANY, vec![f.shell(0.0), floor]);
    limbs::outline(scene, f);
    let free = mask(&[FAT]);
    let wall = above(f.z(34.0));
    scene.paint(MUSCLE, free, vec![f.shell(f.fat), wall]);
    scene.paint(FAT, mask(&[MUSCLE]), vec![f.cavity(), wall]);
    sacrum(scene, f);
    for side in [-1.0, 1.0] {
        muscles(scene, f, side);
        hip(scene, f, side);
        limbs::femur(scene, f, side);
        vessels(scene, f, side);
    }
    let joint = solid(f.at(1.0, [0.0, -62.0, 2.0]), [3.0, 10.0, 17.0]);
    scene.paint(CARTILAGE, mask(&[BONE, MARROW, FAT, MUSCLE]), vec![joint]);
}

/// The fifth lumbar body, the wings of the sacrum, its lower part and the coccyx, curved backwards.
fn sacrum(scene: &mut Scene, f: &Frame) {
    let over = mask(&[FAT, MUSCLE]);
    let at = |p: P| f.at(1.0, p);
    for side in [-1.0, 1.0] {
        let back = rod(
            f.at(side, [24.0, 82.0, 175.0]),
            f.at(side, [14.0, 92.0, 70.0]),
            [19.0, 6.0],
        );
        scene.paint(MUSCLE, over, vec![back]);
    }
    let parts: [(P, P, f64); 3] = [
        ([0.0, 57.0, 98.0], [54.0, 16.0, 24.0], 0.55),
        ([0.0, 78.0, 68.0], [40.0, 11.5, 25.0], 0.55),
        ([0.0, 91.0, 36.0], [23.0, 7.5, 22.0], 0.1),
    ];
    let form = |(c, a, lean): (P, P, f64), d: f64| {
        Pose::new(at(c), [0.0, -lean, 1.0], 0.0).solid([0.0; 3], a.map(|v| v * f.size - d))
    };
    for part in parts {
        scene.paint(BONE, over, vec![form(part, 0.0)]);
    }
    for part in parts {
        scene.paint(VERTEBRAL, mask(&[BONE]), vec![form(part, 1.5)]);
    }
    let tail = rod(at([0.0, 92.0, 16.0]), at([0.0, 80.0, -4.0]), [5.5, 3.0]);
    scene.paint(BONE, over, vec![tail]);
    let body = |d: f64| column(0.0, 40.0 * f.size, 25.0 * f.size - d, 17.0 * f.size - d);
    let low = above(f.z(116.0));
    scene.paint(BONE, over | mask(&[VERTEBRAL]), vec![body(0.0), low]);
    scene.paint(VERTEBRAL, mask(&[BONE]), vec![body(1.4), above(f.z(127.0))]);
    let disc = vec![body(0.0), low, below(f.z(126.0))];
    scene.paint(ANNULUS, mask(&[BONE]), disc);
    let disc = vec![body(0.0), above(f.z(155.0)), below(f.z(165.0))];
    scene.paint(ANNULUS, mask(&[BONE, VERTEBRAL]), disc);
    let sac = rod(at([0.0, 66.0, 180.0]), at([0.0, 80.0, 82.0]), [8.5, 3.0]);
    scene.paint(CSF, over | mask(&[BONE, VERTEBRAL]), vec![sac]);
}

/// Gluteal muscles, iliopsoas, obturator internus.
fn muscles(scene: &mut Scene, f: &Frame, side: f64) {
    let from = match f.joined {
        true => add(PSOAS, [0.0, 0.0, BELOW]),
        false => [48.0, 14.0, 190.0],
    };
    let free = mask(&[FAT]);
    let at = |p: P| f.at(side, p);
    let inside = f.shell(f.fat * 0.75);
    let large = Pose::new(
        at([80.0, 66.0, 22.0]),
        [0.45 * side, -0.25, 1.0],
        0.25 * side,
    );
    let body = large.solid([0.0; 3], [58.0 * f.size, 25.0 * f.size, 100.0]);
    scene.paint(MUSCLE, free, vec![inside, body]);
    let middle = Pose::new(at([124.0, 6.0, 80.0]), [-0.12 * side, 0.1, 1.0], 0.2 * side);
    let body = middle.solid([0.0; 3], [23.0 * f.size, 46.0 * f.size, 66.0]);
    scene.paint(MUSCLE, free, vec![inside, body]);
    let runs = [
        (
            from,
            [82.0, -32.0, 62.0],
            [if f.joined { 22.0 } else { 20.0 }, 20.0],
        ),
        ([82.0, -32.0, 62.0], [92.0, -42.0, 18.0], [20.0, 14.0]),
        ([92.0, -42.0, 18.0], [104.0, -4.0, -42.0], [14.0, 8.0]),
    ];
    for (from, to, radii) in runs {
        scene.paint(MUSCLE, free, vec![rod(at(from), at(to), radii)]);
    }
    // The front of the thigh and the adductors below the pubis.
    for (c, a) in [
        ([112.0, -36.0, -10.0], [36.0, 26.0, 60.0]),
        ([46.0, -34.0, -28.0], [32.0, 24.0, 24.0]),
    ] {
        scene.paint(MUSCLE, free, vec![inside, solid(at(c), a)]);
    }
    let plate = Pose::new(at([54.0, 6.0, 4.0]), [0.12 * side, 0.0, 1.0], 0.2 * side);
    let body = plate.solid([0.0; 3], [9.0, 33.0, 34.0]);
    scene.paint(MUSCLE, free, vec![body]);
}

/// The wing of an ilium about `c`, with the muscle that lines it, inside `within`.
pub fn wing(scene: &mut Scene, c: P, side: f64, size: f64, within: Con) {
    let plate = Pose::new(c, [-0.8 * side, -0.52, 0.3], 0.0);
    let semi = [58.0 * size, 62.0 * size];
    let lining = plate.solid([0.0, 0.0, 6.0], [semi[0], semi[1], 13.0]);
    scene.paint(MUSCLE, mask(&[FAT]), vec![within, lining]);
    bone(scene, mask(&[FAT, MUSCLE]), 1.5, |d| {
        vec![
            within,
            plate.solid([0.0; 3], [semi[0] - d, semi[1] - d, 7.0 - d]),
        ]
    });
}

fn ilium(scene: &mut Scene, f: &Frame, side: f64) {
    let c = f.at(side, [98.0, 24.0, 92.0]);
    wing(scene, c, side, f.size, f.shell(f.fat + 2.0));
}

/// What of a joined pelvis reaches into the abdomen above it: muscles, the wings of the ilia and the vessels.
pub fn upper(scene: &mut Scene, f: &Frame) {
    for side in [-1.0, 1.0] {
        muscles(scene, f, side);
        ilium(scene, f, side);
        vessels(scene, f, side);
    }
}

/// Ilium, socket, pubis and ischium of one side, one bone inside one rind.
fn hip(scene: &mut Scene, f: &Frame, side: f64) {
    let at = |p: P| f.at(side, p);
    ilium(scene, f, side);
    let head = at(HIP);
    // The socket is open to the side, to the front and below.
    let n = [0.8 * side, -0.25, -0.55];
    let open = |d: f64| Con::Plane {
        n,
        d: (0..3).map(|i| n[i] * head[i]).sum::<f64>() + 9.0 - d,
    };
    let runs = [
        ([88.0, 6.0, 48.0], [88.0, 28.0, 84.0], [17.0, 11.0]),
        ([82.0, 26.0, 78.0], [54.0, 58.0, 92.0], [10.0, 9.0]),
        ([72.0, -24.0, 24.0], [13.0, -62.0, 12.0], [11.0, 8.5]),
        ([13.0, -62.0, 12.0], [12.0, -60.0, -8.0], [9.0, 7.5]),
        ([12.0, -60.0, -8.0], [42.0, 14.0, -40.0], [7.0, 7.0]),
        ([80.0, 20.0, 14.0], [56.0, 34.0, -34.0], [15.0, 15.0]),
    ];
    let over = mask(&[FAT, MUSCLE, MARROW]);
    let cup = |d: f64| vec![solid(head, [36.0 - d; 3]), open(d)];
    scene.paint(BONE, over, cup(0.0));
    for (from, to, r) in runs {
        scene.paint(BONE, over, vec![rod(at(from), at(to), r)]);
    }
    scene.paint(MARROW, mask(&[BONE]), cup(1.8));
    for (from, to, r) in runs {
        let inner = rod(at(from), at(to), r.map(|v| v - 1.8));
        scene.paint(MARROW, mask(&[BONE]), vec![inner]);
    }
}

/// The forks of the aorta and of the vena cava in a body, in the frame of its abdomen.
pub const AORTA: P = [9.0, 18.0, -84.0];
pub const CAVA: P = [-15.0, 21.0, -96.0];

/// The external iliac and femoral vessels, and the internal ones behind.
fn vessels(scene: &mut Scene, f: &Frame, side: f64) {
    let free = mask(&[FAT, MUSCLE]);
    if f.joined {
        // From the forks in front of the spine; the right artery crosses the vein.
        let common = |from: P, to: P, r: [f64; 2]| {
            let from = add(from, [0.0, 0.0, BELOW - f.up]);
            vec![rod(from, f.at(side, to), r)]
        };
        let vein = common(CAVA, [39.0, 7.0, 92.0], [7.5, 6.5]);
        scene.paint(BLOOD, free, vein);
        let artery = common(AORTA, [50.0, 2.0, 92.0], [6.5, 5.5]);
        scene.paint(BLOOD, free, artery);
    }
    let runs: [(P, P, f64); 3] = [
        ([26.0, 16.0, 150.0], [50.0, 2.0, 92.0], 5.5),
        ([50.0, 2.0, 92.0], [76.0, -66.0, 26.0], 5.0),
        ([76.0, -66.0, 26.0], [80.0, -52.0, -190.0], 4.5),
    ];
    for &(from, to, r) in &runs[usize::from(f.joined)..] {
        let artery = rod(f.at(side, from), f.at(side, to), [r, r]);
        scene.paint(BLOOD, free, vec![artery]);
        let beside = [-11.0, 5.0, 0.0];
        let vein = rod(
            f.at(side, add(from, beside)),
            f.at(side, add(to, beside)),
            [r + 1.0; 2],
        );
        scene.paint(BLOOD, free, vec![vein]);
    }
    let deep = rod(
        f.at(side, [38.0, 14.0, 110.0]),
        f.at(side, [48.0, 40.0, 62.0]),
        [4.0, 3.0],
    );
    scene.paint(BLOOD, free, vec![deep]);
}

/// The levator: a funnel that hangs from the side walls to the anal canal.
pub fn sling(scene: &mut Scene, f: &Frame) {
    let c = f.at(1.0, [0.0, 20.0, 14.0]);
    let bowl = solid(c, [45.0 * f.size, 50.0 * f.size, 50.0]);
    let inside = outside(c, [41.5 * f.size, 46.5 * f.size, 46.5]);
    scene.paint(MUSCLE, mask(&[FAT]), vec![bowl, inside, below(f.z(8.0))]);
}

/// A rectum along the sacrum, `back` mm further back than behind a prostate, and the anal canal.
pub fn rectum(scene: &mut Scene, f: &Frame, back: f64, gas: f64) {
    let at = |p: P| f.at(1.0, [p[0], p[1] + back, p[2]]);
    let run = [
        (at([34.0, 18.0, 112.0]), 13.0),
        (at([6.0, 54.0, 82.0]), 14.0),
        (at([0.0, 60.0, 48.0]), 15.5),
        (at([0.0, 41.0, 6.0]), 14.5),
        (at([0.0, 40.0, -14.0]), 11.0),
        (at([0.0, 54.0, -46.0]), 9.5),
    ];
    let over = mask(&[FAT, MUSCLE]);
    for p in run.windows(2) {
        scene.paint(BOWEL, over, vec![rod(p[0].0, p[1].0, [p[0].1, p[1].1])]);
    }
    for p in run[..5].windows(2) {
        let r = [p[0].1, p[1].1].map(|v| (v - 3.0) * gas);
        scene.paint(GAS, mask(&[BOWEL]), vec![rod(p[0].0, p[1].0, r)]);
    }
}
