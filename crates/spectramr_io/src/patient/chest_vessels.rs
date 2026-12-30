//! The great vessels and the airways of a chest as rods between the points of their courses. The record holds the points
//! that were drawn, `(x, y, z, radius)`: `aorta_anatomy` fits its nets to them. Places are assumptions. The radii of
//! the aorta are the means of men and women in Davis 2014 (10.1186/1532-429X-16-9), those of the others assumptions.

use super::body::*;
use super::chest_wall::Wall;
use super::draw::{Rec, Record, floats, put};
use super::shape::{Con, Scene, mask};
use super::tissue::*;

/// `(x, y, z, radius)` in the direction of the blood, mm.
type Course = &'static [[f64; 4]];

const AORTA: Course = &[
    [9.0, -12.0, 22.0, 11.4],
    [5.0, -15.0, 31.0, 15.0],
    [-1.0, -20.0, 41.0, 11.7],
    [-9.0, -26.0, 56.0, 13.0],
    [-14.0, -28.0, 73.0, 13.0],
    [-13.0, -25.0, 90.0, 13.0],
    [-6.0, -18.0, 104.0, 12.6],
    [7.0, -6.0, 111.0, 11.8],
    [19.0, 12.0, 109.0, 11.0],
    [26.0, 30.0, 97.0, 10.2],
    [28.0, 42.0, 78.0, 9.9],
    [27.0, 47.0, 50.0, 9.7],
    [26.0, 47.0, 10.0, 9.4],
    [23.0, 46.0, -40.0, 9.1],
    [15.0, 43.0, -100.0, 8.8],
];
const BRANCHES: [(&str, Course); 3] = [
    (
        "brachiocephalic",
        &[
            [-6.0, -18.0, 104.0, 6.2],
            [-14.0, -15.0, 128.0, 6.0],
            [-27.0, -11.0, 164.0, 5.6],
        ],
    ),
    (
        "carotid_left",
        &[
            [7.0, -6.0, 111.0, 3.7],
            [13.0, -8.0, 130.0, 3.6],
            [20.0, -6.0, 164.0, 3.5],
        ],
    ),
    (
        "subclavian_left",
        &[
            [18.0, 10.0, 109.5, 4.6],
            [25.0, 10.0, 130.0, 4.5],
            [42.0, 8.0, 164.0, 4.3],
        ],
    ),
];
/// Beside and behind the ascending aorta with room for its aneurysm: `tests/test_both_circulations.py` measures the wall that is left.
const PULMONARY: [(&str, Course); 3] = [
    (
        "pulmonary_trunk",
        &[
            [35.0, -48.0, 38.0, 12.0],
            [39.0, -37.0, 51.0, 12.5],
            [39.0, -20.0, 63.0, 12.0],
            [33.0, -5.0, 70.0, 11.0],
        ],
    ),
    (
        "pulmonary_right",
        &[
            [33.0, -5.0, 70.0, 9.5],
            [13.0, 9.0, 65.0, 9.2],
            [-10.0, 14.5, 60.0, 9.0],
            [-36.0, 14.0, 56.0, 8.5],
            [-54.0, 15.0, 42.0, 7.5],
            [-58.0, 24.0, 0.0, 5.0],
            [-60.0, 34.0, -40.0, 3.0],
        ],
    ),
    (
        "pulmonary_left",
        &[
            [33.0, -5.0, 70.0, 9.5],
            [45.0, 10.0, 77.0, 9.0],
            [57.0, 22.0, 66.0, 8.0],
            [62.0, 30.0, 42.0, 7.0],
            [66.0, 36.0, 0.0, 4.5],
            [66.0, 42.0, -40.0, 3.0],
        ],
    ),
];
const VEINS: [(&str, Course); 7] = [
    (
        "vena_cava_superior",
        &[
            [-33.0, -14.0, 116.0, 8.0],
            [-37.0, -10.0, 80.0, 9.0],
            [-34.0, -8.0, 30.0, 9.0],
        ],
    ),
    (
        "brachiocephalic_vein_left",
        &[
            [34.0, -30.0, 150.0, 5.5],
            [14.0, -36.0, 129.0, 6.0],
            [-33.0, -20.0, 118.0, 6.5],
        ],
    ),
    (
        "brachiocephalic_vein_right",
        &[[-46.0, -20.0, 164.0, 5.5], [-33.0, -16.0, 118.0, 6.5]],
    ),
    (
        "vena_cava_inferior",
        &[
            // Beside the aorta, where the abdomen has it, then through the liver.
            [-15.0, 44.0, -175.0, 10.0],
            [-16.0, 43.0, -112.0, 10.0],
            [-26.0, 18.0, -70.0, 11.0],
            [-31.0, 0.0, -10.0, 11.0],
        ],
    ),
    (
        "pulmonary_vein_right",
        &[
            [-62.0, 26.0, 16.0, 4.0],
            [-34.0, 22.0, 22.0, 6.5],
            [-8.0, 17.0, 22.0, 6.5],
        ],
    ),
    (
        "pulmonary_vein_left_upper",
        &[
            [60.0, 0.0, 44.0, 3.5],
            [38.0, 8.0, 36.0, 5.5],
            [14.0, 14.0, 26.0, 6.0],
        ],
    ),
    (
        "pulmonary_vein_left_lower",
        &[
            [64.0, 34.0, 6.0, 4.0],
            [44.0, 27.0, 14.0, 5.5],
            [14.0, 17.0, 18.0, 6.0],
        ],
    ),
];
/// Branches in the lungs, arteries and veins as one: from, to, and the radii at both ends.
const LUNG_VESSELS: [([f64; 3], [f64; 3], [f64; 2]); 7] = [
    ([50.0, 14.0, 62.0], [66.0, 10.0, 112.0], [4.0, 1.0]),
    ([54.0, 14.0, 60.0], [84.0, -32.0, 74.0], [3.5, 1.0]),
    ([56.0, 18.0, 46.0], [106.0, 14.0, 40.0], [3.5, 1.0]),
    ([58.0, 12.0, 34.0], [92.0, -44.0, 16.0], [3.0, 1.0]),
    ([60.0, 26.0, 4.0], [108.0, 20.0, -34.0], [3.0, 1.0]),
    ([60.0, 28.0, 0.0], [88.0, 58.0, -44.0], [3.0, 1.0]),
    ([57.0, 24.0, 30.0], [94.0, 58.0, 40.0], [3.0, 1.0]),
];
/// Lumens of the airways and their wall of cartilage, mm.
const AIRWAYS: [([f64; 3], [f64; 3], [f64; 2]); 5] = [
    ([-7.0, 8.0, 170.0], [-9.0, 14.0, 118.0], [8.5, 8.5]),
    ([-9.0, 14.0, 118.0], [-5.0, 27.0, 82.0], [8.5, 8.5]),
    ([-5.0, 27.0, 82.0], [-40.0, 31.0, 51.0], [7.0, 6.0]),
    ([-5.0, 27.0, 82.0], [44.0, 28.0, 43.0], [6.5, 5.5]),
    ([-40.0, 31.0, 51.0], [-54.0, 38.0, 6.0], [5.0, 3.0]),
];
const RINGS: f64 = 1.8;

pub(super) struct Vessels {
    pub pulmonary: Vec<Vec<[f64; 4]>>,
}

/// Where the points of a course lie: `heart` how far the heart has gone down, which the vessels follow the less the
/// higher they are.
pub(super) fn moved(wall: &Wall, heart: f64, [x, y, z]: [f64; 3]) -> [f64; 3] {
    let share = ((110.0 - z) / 60.0).clamp(0.0, 1.0);
    wall.at(x, y, z - heart * share)
}

fn rods(points: &[[f64; 4]], more: f64) -> Vec<Con> {
    let joint = |p: &[f64; 4]| [p[0], p[1], p[2]];
    let piece = |p: &[[f64; 4]]| Con::Rod {
        from: joint(&p[0]),
        to: joint(&p[1]),
        radii: [p[0][3] + more, p[1][3] + more],
    };
    points.windows(2).map(piece).collect()
}

/// The aorta: down to the diaphragm it is beside the spine, then in front of it, where the abdomen goes on with it.
pub(super) fn aorta(wall: &Wall, heart: f64) -> Vec<[f64; 4]> {
    let own = AORTA.iter().map(|&[x, y, z, r]| {
        let still = if z < 100.0 && y > 0.0 { 0.0 } else { heart };
        let p = moved(wall, still, [x, y, z]);
        [p[0], p[1], p[2], r]
    });
    // `abdomen` has it 9 mm to the left and 28 mm in front of vertebrae of 46 mm times its size.
    let y = 18.0 + 24.0 * wall.size;
    own.chain([[9.0, y, -145.0, 8.8], [9.0, y, -175.0, 8.8]])
        .collect()
}

pub(super) fn root_of_lung_artery(wall: &Wall, heart: f64) -> [f64; 4] {
    let [x, y, z, r] = PULMONARY[0].1[0];
    let p = moved(wall, heart, [x, y, z]);
    [p[0], p[1], p[2], r]
}

pub(super) fn draw(
    scene: &mut Scene,
    record: &mut Record,
    wall: &Wall,
    heart: f64,
    aorta: &[[f64; 4]],
) -> Vessels {
    let soft = mask(&[FAT, LUNG, MUSCLE]);
    let beside = mask(&[LUNG]);
    let at = |course: Course| -> Vec<[f64; 4]> {
        let one = |&[x, y, z, r]: &[f64; 4]| {
            let p = moved(wall, heart, [x, y, z]);
            [p[0], p[1], p[2], r]
        };
        course.iter().map(one).collect()
    };
    // Airways and gullet behind the vessels.
    for (from, to, radii) in AIRWAYS {
        let [from, to] = [from, to].map(|p| moved(wall, heart, p));
        let tube = |more: f64| Con::Rod {
            from,
            to,
            radii: radii.map(|r| r + more),
        };
        scene.paint(CARTILAGE, soft | mask(&[GAS]), vec![tube(RINGS)]);
    }
    for (from, to, radii) in AIRWAYS {
        let [from, to] = [from, to].map(|p| moved(wall, heart, p));
        scene.paint(GAS, mask(&[CARTILAGE]), vec![Con::Rod { from, to, radii }]);
    }
    for (from, to) in [
        ([-2.0, 30.0, 170.0], [6.0, 42.0, 60.0]),
        ([6.0, 42.0, 60.0], [6.0, 40.0, -60.0]),
        ([6.0, 40.0, -60.0], [16.0, 18.0, -112.0]),
    ] {
        let [from, to] = [from, to].map(|p| wall.at(p[0], p[1], p[2]));
        let gullet = |r: f64| Con::Rod {
            from,
            to,
            radii: [r; 2],
        };
        scene.paint(FAT, beside, vec![gullet(8.0)]);
        scene.paint(MUSCLE, soft, vec![gullet(5.5)]);
    }
    let mut said = Record::new();
    let mut keep = |name: &str, points: &[[f64; 4]]| {
        let rows = points.iter().map(|p| floats(p)).collect();
        put(&mut said, name, Rec::L(rows));
    };
    for (_, course) in VEINS {
        for rod in rods(&at(course), 0.0) {
            scene.paint(BLOOD, soft | mask(&[LIVER]), vec![rod]);
        }
    }
    for s in [-1.0, 1.0] {
        for (from, to, radii) in LUNG_VESSELS {
            let [from, to] = [from, to].map(|[x, y, z]| moved(wall, heart, [s * x, y, z]));
            scene.paint(BLOOD, beside, vec![Con::Rod { from, to, radii }]);
        }
    }
    let mut pulmonary = Vec::new();
    for (name, course) in PULMONARY {
        let points = at(course);
        for rod in rods(&points, 0.0) {
            scene.paint(BLOOD, soft, vec![rod]);
        }
        keep(name, &points);
        pulmonary.push(points);
    }
    // Fat keeps the aorta apart from the lung.
    for rod in rods(aorta, 3.0) {
        scene.paint(FAT, beside, vec![rod]);
    }
    // Of a joined chest it goes on through the place of the abdomen.
    let belly = if wall.joined { mask(&[LIVER]) } else { 0 };
    for rod in rods(aorta, 0.0) {
        scene.paint(BLOOD, soft | belly | mask(&[MYOCARDIUM]), vec![rod]);
    }
    keep("aorta", aorta);
    for (name, course) in BRANCHES {
        let points = at(course);
        for rod in rods(&points, 0.0) {
            scene.paint(BLOOD, soft, vec![rod]);
        }
        keep(name, &points);
    }
    put(record, "great_vessels", Rec::M(said));
    put(record, "great_vessels_status", Rec::S("assumption".into()));
    Vessels { pulmonary }
}
