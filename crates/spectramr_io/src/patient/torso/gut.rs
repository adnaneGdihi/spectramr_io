//! Stomach with a level of fluid, duodenum, loops of small bowel and a colon with haustra and gas.

use super::{P, between, rod};
use crate::patient::body::*;
use crate::patient::shape::{Con, Scene, mask};
use crate::patient::tissue::{FAT, FLUID};

/// Share of the excursion of the liver that the stomach follows.
const FOLLOWS: f64 = 0.85;

/// `gas` sets the level in the stomach and the colon.
pub fn draw(scene: &mut Scene, size: f64, cavity: Con, breath: &Breath, gas: f64) {
    let free = mask(&[FAT]);
    let at = |p: P, share: f64| breath.carry([p[0] * size, p[1] * size, p[2]], share);
    let hold = |p: P| at(p, FOLLOWS);
    let run = [
        (hold([56.0, 6.0, 60.0]), 36.0),
        (hold([54.0, -36.0, 14.0]), 28.0),
        (hold([10.0, -56.0, -20.0]), 18.0),
        (hold([-22.0, -38.0, 2.0]), 9.0),
    ];
    // The wall, then what it holds, then gas in the front of a patient on the back.
    for pair in run.windows(2) {
        let [(from, r0), (to, r1)] = [pair[0], pair[1]];
        scene.paint(BOWEL, free, vec![cavity, rod(from, to, [r0, r1])]);
    }
    for pair in run.windows(2) {
        let [(from, r0), (to, r1)] = [pair[0], pair[1]];
        let lumen = rod(from, to, [r0 - 4.0, r1 - 4.0]);
        scene.paint(FLUID, mask(&[BOWEL]), vec![lumen]);
        let level = anterior((-50.0 + 24.0 * gas) * size);
        scene.paint(GAS, mask(&[FLUID]), vec![lumen, level]);
    }
    colon(scene, size, cavity, breath, gas);
    let c_loop = [
        hold([-24.0, -36.0, 0.0]),
        at([-44.0, -18.0, -8.0], 0.5),
        at([-46.0, -4.0, -60.0], 0.3),
        [16.0 * size, -4.0 * size, -74.0],
        [34.0 * size, -16.0 * size, -34.0],
    ];
    for pair in c_loop.windows(2) {
        scene.paint(BOWEL, free, vec![rod(pair[0], pair[1], [10.0, 10.0])]);
    }
    for pair in c_loop.windows(2) {
        let lumen = rod(pair[0], pair[1], [4.5, 4.5]);
        scene.paint(FLUID, mask(&[BOWEL]), vec![lumen]);
    }
    loops(scene, size, cavity, 0.0, &LOOPS);
}

/// Levels and depths of the loops of small bowel in an abdomen.
const LOOPS: [(f64, f64); 11] = [
    (-52.0, -22.0),
    (-88.0, -8.0),
    (-96.0, -36.0),
    (-104.0, -66.0),
    (-116.0, -16.0),
    (-124.0, -46.0),
    (-132.0, -72.0),
    (-144.0, -20.0),
    (-152.0, -48.0),
    (-160.0, -74.0),
    (-174.0, -30.0),
];

/// Loops of small bowel from side to side at the heights and depths of `rows`, each running into the next.
pub fn loops(scene: &mut Scene, size: f64, cavity: Con, up: f64, rows: &[(f64, f64)]) {
    let mut from: Option<P> = None;
    let mut runs = Vec::new();
    for (i, &(z, y)) in rows.iter().enumerate() {
        let side = if i % 2 == 0 { 1.0 } else { -1.0 };
        let wave = 14.0 * (2.4 * i as f64).sin();
        let half = 66.0 + wave;
        let start = [side * half * size, (y + 8.0) * size, z + up + 5.0];
        let middle = [1.4 * wave * size, (y - 8.0) * size, z + up - 5.0];
        let end = [-side * half * size, (y + 6.0) * size, z + up + 4.0];
        runs.extend(from.map(|p| (p, start)));
        runs.extend([(start, middle), (middle, end)]);
        from = Some(end);
    }
    for &(a, b) in &runs {
        let wall = rod(a, b, [11.5, 12.5]);
        scene.paint(BOWEL, mask(&[FAT]), vec![cavity, wall]);
    }
    for &(a, b) in runs.iter().step_by(2) {
        scene.paint(FLUID, mask(&[BOWEL]), vec![rod(a, b, [5.0, 6.0])]);
    }
}

/// A frame of four parts whose haustra are balls in a row.
fn colon(scene: &mut Scene, size: f64, cavity: Con, breath: &Breath, gas: f64) {
    let at = |p: P, share: f64| breath.carry([p[0] * size, p[1] * size, p[2]], share);
    let hepatic = at([-106.0, 2.0, -58.0], 0.5);
    let splenic = at([104.0, -14.0, 26.0], 0.7);
    let course = [
        ([-108.0 * size, 10.0 * size, -175.0], hepatic, [24.0, 22.0]),
        (hepatic, [-52.0 * size, -62.0 * size, -62.0], [21.0, 20.0]),
        (
            [-52.0 * size, -62.0 * size, -62.0],
            [30.0 * size, -68.0 * size, -68.0],
            [20.0, 20.0],
        ),
        ([30.0 * size, -68.0 * size, -68.0], splenic, [19.0, 18.0]),
        (splenic, [112.0 * size, 24.0 * size, -70.0], [16.0, 15.0]),
        (
            [112.0 * size, 24.0 * size, -70.0],
            [106.0 * size, 14.0 * size, -175.0],
            [15.0, 15.0],
        ),
    ];
    let free = mask(&[FAT]);
    for (from, to, r) in course {
        let long = (0..3)
            .map(|i| (to[i] - from[i]).powi(2))
            .sum::<f64>()
            .sqrt();
        let count = (long / (1.35 * r[0])).round().max(1.0);
        for i in 0..count as usize {
            let t = i as f64 / count;
            let wide = r[0] + t * (r[1] - r[0]);
            let ball = solid(between(from, to, t), [wide; 3]);
            scene.paint(BOWEL, free, vec![cavity, ball]);
        }
        let core = rod(from, to, r.map(|v| 0.82 * v));
        scene.paint(BOWEL, free, vec![cavity, core]);
    }
    for (from, to, r) in course {
        let lumen = rod(from, to, r.map(|v| 0.82 * v - 2.0));
        let deep = from[1].min(to[1]) + (0.9 * gas - 0.1) * r[0];
        let hollow = vec![cavity, lumen, anterior(deep)];
        scene.paint(GAS, mask(&[BOWEL]), hollow);
    }
}
