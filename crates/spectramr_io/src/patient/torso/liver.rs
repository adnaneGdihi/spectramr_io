//! Liver, gallbladder and spleen: a liver that fills the right dome of the diaphragm, is cut flat below and tapers
//! to the left, its portal and hepatic veins, and a spleen curved about the stomach.

use super::change::Change;
use super::tissues::BILE;
use super::wall::{Build, domes};
use super::{P, Pose, rod};
use crate::patient::body::*;
use crate::patient::shape::{Con, Scene, mask};
use crate::patient::tissue::FAT;

/// How large the liver and the spleen of a person are, as factors on their lengths.
pub struct Size {
    pub organ: f64,
    pub spleen: f64,
}

/// Where the diseases find their organs.
#[derive(Clone, Copy, Debug)]
pub struct Upper {
    pub gallbladder: Pose,
    /// Semi-axes of its lumen.
    pub gallbladder_axes: P,
}

/// The junction of the portal vein and its fork, at rest.
pub const CONFLUENCE: P = [-6.0, -7.0, -2.0];
const FORK: P = [-36.0, -10.0, 12.0];

/// Where the bile duct leaves the liver.
pub const PORTA: P = [-42.0, -14.0, 6.0];

pub fn draw(scene: &mut Scene, b: &Build, breath: &Breath, size: &Size, change: &Change) -> Upper {
    let s = b.size;
    let free = mask(&[FAT]);
    let cavity = b.cavity();
    let at = |p: P| breath.carry([p[0] * s, p[1] * s, p[2]], 1.0);
    // The visceral face looks down, back and to the left.
    let visceral = |through: P| {
        let n = [0.33, 0.34, -0.88];
        let p = at(through);
        Con::Plane {
            n,
            d: (0..3).map(|i| n[i] * p[i]).sum(),
        }
    };
    let [dome, left_dome] = domes(b, breath, 4.0);
    let middle_up = super::above(at([0.0, 0.0, 14.0])[2]);
    let grown = size.organ * change.right_liver;
    let right = Con::In {
        c: at([-70.0, -8.0, 14.0]),
        a: [77.0 * s * grown, 74.0 * s * grown, 87.0 * grown],
        rot: 0.0,
    };
    let face = visceral([-70.0, 0.0, -24.0]);
    scene.paint(LIVER, free, vec![cavity, dome, right, face]);
    if b.joined {
        // Up to the dome of a thorax, which cuts it, on the widest section of the lobe.
        let cap = solid(
            at([-70.0, -8.0, 14.0]),
            [77.0 * s * grown, 74.0 * s * grown, 126.0],
        );
        scene.paint(LIVER, free, vec![cavity, cap, middle_up]);
    }
    let k = size.organ * change.left_liver;
    let lobe = Pose::new(at([14.0, -44.0, 52.0]), [0.95, 0.05, 0.28], 0.0);
    let left = lobe.solid([0.0; 3], [27.0 * k, 32.0 * k, 72.0 * k]);
    let under = visceral([0.0, -40.0, 20.0]);
    let mut lobe_in = vec![cavity, left, under];
    // The diaphragm of a thorax lies higher.
    lobe_in.extend((!b.joined).then_some(left_dome));
    scene.paint(LIVER, free, lobe_in);
    let middle = lobe.solid([0.0; 3], [27.0 * k, 32.0 * k, 72.0 * k]);
    scene.paint(LIVER, free, vec![cavity, dome, middle, under]);
    if b.joined {
        let cap = lobe.solid([0.0; 3], [56.0, 32.0 * k, 72.0 * k]);
        scene.paint(LIVER, free, vec![cavity, cap, under, middle_up]);
    }
    let caudate = solid(at([-12.0, 6.0, 44.0]), [15.0 * k, 11.0 * k, 24.0 * k]);
    scene.paint(LIVER, free, vec![caudate]);
    // The fissure of the round ligament, from the front edge.
    let cleft = Pose::new(at([-14.0, -58.0, 6.0]), [0.12, 0.3, 1.0], 0.0);
    scene.paint(
        FAT,
        mask(&[LIVER]),
        vec![cleft.solid([0.0; 3], [2.2, 26.0, 34.0])],
    );

    let own = mask(&[LIVER, FAT]);
    let fork = at(FORK);
    let cava = at([-17.0, 18.0, 88.0]);
    for (from, to, radii) in [
        (breath.carry(CONFLUENCE, 0.6), fork, [6.0, 6.0]),
        (fork, at([-72.0, -2.0, 34.0]), [5.0, 3.6]),
        (
            at([-72.0, -2.0, 34.0]),
            at([-112.0, 16.0, 44.0]),
            [3.4, 1.6],
        ),
        (
            at([-72.0, -2.0, 34.0]),
            at([-100.0, -36.0, 22.0]),
            [3.2, 1.6],
        ),
        (fork, at([-16.0, -40.0, 46.0]), [4.5, 3.4]),
        (
            at([-16.0, -40.0, 46.0]),
            at([36.0, -52.0, 58.0]),
            [3.0, 1.5],
        ),
        (at([-112.0, 20.0, 6.0]), cava, [1.8, 5.0]),
        (at([-62.0, -50.0, 26.0]), cava, [1.8, 4.8]),
        (at([30.0, -40.0, 66.0]), cava, [1.6, 4.4]),
    ] {
        scene.paint(BLOOD, own, vec![rod(from, to, radii)]);
    }
    let gallbladder = Pose::new(at([-55.0, -40.0, -34.0]), [-0.04, 0.92, 0.38], 0.0);
    let gallbladder_axes = [13.5, 13.0, 36.0].map(|v| v * size.organ);
    let duct = [at(PORTA), breath.carry([-27.0, 0.0, -34.0], 0.6)];
    let place = own | mask(&[BLOOD]);
    let bag = gallbladder.solid([0.0; 3], gallbladder_axes);
    scene.paint(BILE, own, vec![bag]);
    let neck = gallbladder.at([0.0, 0.0, 0.93 * gallbladder_axes[2]]);
    scene.paint(BILE, own, vec![rod(neck, duct[0], [2.4, 1.6])]);
    scene.paint(BILE, place, vec![rod(duct[0], duct[1], [2.8, 2.6])]);

    // The spleen lies along the tenth rib; the stomach has pressed a hollow into it.
    let k = size.spleen * change.spleen;
    let along = Pose::new(at([98.0, 32.0, 40.0]), [0.12, 0.5, 0.86], 0.35);
    let whole = along.solid([0.0; 3], [32.0 * k, 47.0 * k, 62.0 * k]);
    let hollow = along.outside([-38.0 * k, -14.0 * k, 0.0], [30.0 * k, 50.0 * k, 80.0 * k]);
    let [_, under] = domes(b, breath, 4.0);
    scene.paint(SPLEEN, free, vec![cavity, under, whole, hollow]);
    Upper {
        gallbladder,
        gallbladder_axes,
    }
}
