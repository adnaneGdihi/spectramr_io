//! The pancreas of an abdomen, drawn when the spec asks for it: head between the liver and the
//! vena cava, body in front of the aorta, tail towards the spleen. It takes only the place of fat.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::organs::PANCREAS;
use super::shape::{Con, Scene, mask};
use super::tissue::FAT;

/// The draws of the pancreas: a block that no disease and no heart takes.
const DRAWS: u64 = (1 << 20) + 1;
/// Share of the liver's excursion that it follows.
const FOLLOWS: f64 = 0.6;

pub fn add(seed: u64, scene: &mut Scene, record: &mut Record, breath: &Breath) {
    let dr = &mut Draws::own(seed, DRAWS);
    let size = dr.range(0.85, 1.15);
    let bend = dr.range(-3.0, 3.0);
    let fat = mask(&[FAT]);
    let body = [22.0, -6.0 + bend, 2.0];
    for (c, a, rot) in [
        ([1.0, -3.0, -6.0], [13.0, 11.0, 22.0], 0.2),
        (body, [19.0, 7.0, 13.0], -0.15),
        ([46.0, -1.0 + bend / 2.0, 6.0], [21.0, 7.5, 13.0], 0.25),
        ([68.0, 3.0, 9.0], [15.0, 6.5, 12.0], 0.1),
    ] {
        let part = Con::In {
            c: breath.carry(c, FOLLOWS),
            a: a.map(|v| v * size),
            rot,
        };
        scene.paint(PANCREAS, fat, vec![part]);
    }
    put(record, "pancreas_size", Rec::F(size));
    let middle = breath.carry(body, FOLLOWS);
    put(record, "pancreas_centre_mm", floats(&middle));
}
