//! A pancreas with head, neck, body and tail about its duct, and the vessels it lies on.

use super::liver::CONFLUENCE;
use super::{P, rod};
use crate::patient::body::*;
use crate::patient::organs::PANCREAS;
use crate::patient::shape::{Scene, mask};
use crate::patient::tissue::{FAT, FLUID};

/// Share of the excursion of the liver that it follows.
pub const FOLLOWS: f64 = 0.6;

/// Head, neck, body and end of the tail at rest, of a body of size 1.
pub const COURSE: [P; 4] = [
    [-22.0, -8.0, -28.0],
    [-2.0, -17.0, -4.0],
    [36.0, -9.0, 14.0],
    [78.0, 14.0, 32.0],
];

pub fn course(size: f64, breath: &Breath) -> [P; 4] {
    COURSE.map(|p| breath.carry([p[0] * size, p[1] * size, p[2]], FOLLOWS))
}

/// The superior mesenteric vessels and the splenic vein, then the gland in the fat about them.
pub fn draw(scene: &mut Scene, size: f64, organ: f64, breath: &Breath) {
    let free = mask(&[FAT]);
    let at = |p: P| breath.carry([p[0] * size, p[1] * size, p[2]], FOLLOWS);
    let joint = breath.carry(CONFLUENCE, FOLLOWS);
    let bend = at([40.0, 2.0, 12.0]);
    for (from, to, radii) in [
        ([-5.0 * size, -22.0 * size, -110.0], joint, [3.5, 5.0]),
        (joint, bend, [4.2, 3.8]),
        (bend, at([84.0, 24.0, 32.0]), [3.8, 3.0]),
        ([9.0, 8.0, 2.0], [7.0, -12.0 * size, -32.0], [3.2, 3.2]),
        (
            [7.0, -12.0 * size, -32.0],
            [5.0, -20.0 * size, -120.0],
            [3.2, 2.2],
        ),
    ] {
        scene.paint(BLOOD, free, vec![rod(from, to, radii)]);
    }
    let [head, neck, body, tail] = course(size, breath);
    let head_axes = [18.5, 16.0, 29.0].map(|v| v * organ);
    scene.paint(PANCREAS, free, vec![solid(head, head_axes)]);
    let wide = [14.5, 11.5, 14.0, 11.5].map(|v| v * organ);
    let runs = [(head, neck, 0), (neck, body, 1), (body, tail, 2)];
    for (from, to, i) in runs {
        let run = rod(from, to, [wide[i], wide[i + 1]]);
        scene.paint(PANCREAS, free, vec![run]);
    }
    for (from, to, _) in runs {
        scene.paint(FLUID, mask(&[PANCREAS]), vec![rod(from, to, [1.2, 1.0])]);
    }
}
