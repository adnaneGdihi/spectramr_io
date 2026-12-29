//! The upper thighs and the femora with head, neck and shaft.

use super::pelvis::{Frame, HIP};
use super::rod;
use crate::patient::body::solid;
use crate::patient::shape::{ANY, Scene, mask};
use crate::patient::tissue::*;

/// Skin and muscles of both thighs.
pub fn outline(scene: &mut Scene, f: &Frame) {
    let form = |side: f64, d: f64| {
        let top = f.at(side, [86.0, 8.0, -22.0]);
        let low = f.at(side, [86.0, 8.0, -260.0]);
        rod(top, low, [84.0 * f.size - d, 72.0 * f.size - d])
    };
    let sides = [-1.0, 1.0];
    for side in sides {
        scene.paint(FAT, ANY, vec![form(side, 0.0)]);
    }
    for side in sides {
        scene.paint(MUSCLE, mask(&[FAT]), vec![form(side, 0.55 * f.fat)]);
    }
    // The fat of the perineum and behind the pubis.
    let perineum = solid(
        f.at(1.0, [0.0, 16.0, -10.0]),
        [46.0 * f.size, 66.0 * f.size, 60.0],
    );
    scene.paint(FAT, mask(&[MUSCLE]), vec![perineum]);
}

/// Cartilage of the hip about the head, then the bone and its marrow.
pub fn femur(scene: &mut Scene, f: &Frame, side: f64) {
    let at = |p| f.at(side, p);
    let head = at(HIP);
    let around = mask(&[FAT, MUSCLE, BONE, MARROW, CARTILAGE, FLUID]);
    scene.paint(
        CARTILAGE,
        mask(&[BONE, MARROW]),
        vec![solid(head, [27.5; 3])],
    );
    scene.paint(FLUID, mask(&[FAT, MUSCLE]), vec![solid(head, [26.2; 3])]);
    let trochanter = at([140.0, 14.0, -4.0]);
    let bend = at([134.0, 8.0, -34.0]);
    let shaft = at([118.0, 2.0, -260.0]);
    let form = |d: f64| {
        [
            solid(head, [25.0 - d; 3]),
            rod(head, bend, [16.0 - d, 19.0 - d]),
            rod(trochanter, bend, [14.0 - d, 18.0 - d]),
        ]
    };
    for part in form(0.0) {
        scene.paint(BONE, around, vec![part]);
    }
    scene.paint(BONE, around, vec![rod(bend, shaft, [17.0, 14.0])]);
    for part in form(1.5) {
        scene.paint(MARROW, mask(&[BONE]), vec![part]);
    }
    // The cortex of the shaft is thick.
    let core = rod(bend, shaft, [12.0, 7.5]);
    scene.paint(MARROW, mask(&[BONE]), vec![core]);
}
