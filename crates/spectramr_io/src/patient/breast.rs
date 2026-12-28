//! The analytic breasts: an axial slice of a woman lying prone, so both breasts hang towards
//! negative y in front of the chest wall. Breathing does not move them.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::spine;
use super::organs::*;
use super::shape::{ANY, Con, Scene, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

pub struct Breast {
    /// Centre of the glandular tissue on the right and the left, and its semi-axes.
    pub glands: [[f64; 3]; 2],
    pub gland: [f64; 3],
    /// The front of the pectoral muscles.
    wall: f64,
}

/// Height of the middle of the chest.
const CHEST_Y: f64 = 52.0;

pub fn build(dr: &mut Draws, scene: &mut Scene, record: &mut Record) -> Breast {
    let size = dr.range(0.94, 1.06);
    let fat = dr.range(8.0, 16.0);
    let depth = dr.range(62.0, 92.0);
    let width = dr.range(56.0, 66.0);
    let share = dr.range(0.45, 0.8);

    let chest = [150.0 * size, 92.0 * size];
    let shell = |d: f64| column(0.0, CHEST_Y, chest[0] - d, chest[1] - d);
    let top = CHEST_Y - chest[1];
    let base = [80.0 * size, top + 24.0, 0.0];
    let whole = [width, depth, 66.0];
    let side = |s: f64| [s * base[0], base[1], base[2]];
    for s in [-1.0, 1.0] {
        scene.paint(FAT, ANY, vec![solid(side(s), whole)]);
    }
    scene.paint(FAT, ANY, vec![shell(0.0)]);
    scene.paint(MUSCLE, mask(&[FAT]), vec![shell(fat)]);
    let cavity = shell(fat + 14.0);
    // The pectoral muscle bulges into the base of each breast.
    for s in [-1.0, 1.0] {
        let c = [s * 62.0 * size, top + fat + 8.0, 10.0];
        scene.paint(MUSCLE, mask(&[FAT]), vec![solid(c, [52.0, 13.0, 70.0])]);
    }
    let wall = mask(&[MUSCLE]);
    for (x, y) in [(38.0, -74.0), (98.0, -52.0), (124.0, 0.0), (96.0, 54.0)] {
        for s in [-1.0, 1.0] {
            let at = [s * x * size, CHEST_Y + y * size];
            bone(scene, wall, at, [9.0, 4.5], 1.2);
        }
    }
    scene.paint(LUNG, mask(&[FAT, MUSCLE]), vec![cavity]);
    let chest_in = mask(&[LUNG]);
    let heart = [18.0, CHEST_Y - 24.0, 0.0];
    scene.paint(
        FAT,
        chest_in,
        vec![cavity, column(4.0, CHEST_Y - 20.0, 62.0, 46.0)],
    );
    let near = mask(&[FAT]);
    scene.paint(
        MYOCARDIUM,
        near,
        vec![cavity, solid(heart, [46.0, 36.0, 50.0])],
    );
    let inner = solid(heart, [34.0, 25.0, 40.0]);
    scene.paint(BLOOD, mask(&[MYOCARDIUM]), vec![cavity, inner]);
    spine(scene, CHEST_Y + 48.0 * size);

    // Glandular tissue: folded lobes with islands of fat, narrowing towards the nipple.
    let gland = [
        share * width,
        0.8 * depth.min(80.0) * share.max(0.6),
        46.0 * share,
    ];
    let forward = |s: f64| {
        let c = side(s);
        [c[0], c[1] - 0.42 * depth, c[2]]
    };
    let glands = [forward(-1.0), forward(1.0)];
    for (c, s) in glands.into_iter().zip([-1.0, 1.0]) {
        let within = solid(side(s), whole.map(|v| v - 4.0));
        let lobes = Con::Folded {
            c,
            a: gland,
            depth: dr.range(0.2, 0.4),
            count: 9.0,
            phase: dr.range(0.0, TAU),
            sharp: 1.0,
        };
        scene.paint(FIBROGLANDULAR, near, vec![within, lobes]);
        let ducts = [c[0], side(s)[1] - 0.72 * depth, c[2]];
        scene.paint(
            FIBROGLANDULAR,
            near,
            vec![within, solid(ducts, [9.0, 0.24 * depth, 12.0])],
        );
        for _ in 0..7 {
            let (r, angle) = (dr.range(0.35, 0.8), dr.range(0.0, TAU));
            let island = Con::In {
                c: [
                    c[0] + r * gland[0] * angle.cos(),
                    c[1] + r * gland[1] * angle.sin(),
                    c[2] + dr.range(-6.0, 6.0),
                ],
                a: [dr.range(3.0, 8.0), dr.range(2.0, 5.0), 9.0],
                rot: dr.range(0.0, TAU / 2.0),
            };
            scene.paint(FAT, mask(&[FIBROGLANDULAR]), vec![island]);
        }
    }

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "breast_depth_mm", Rec::F(depth));
    put(record, "gland_axes_mm", floats(&gland));
    Breast {
        glands,
        gland,
        wall: top + fat - 5.0,
    }
}

/// One ball in the glandular tissue of one breast, clear of the muscle; it replaces fat as well.
pub fn cancer(ctx: &mut Ctx) -> Result<()> {
    let Anat::Breast(b) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: breast_cancer needs a breast".into(),
        ));
    };
    let severity = ctx.severity(0.1, 1.0);
    let radius = 4.0 + 11.0 * severity;
    let left = ctx.draws.side() > 0.0;
    let (out, angle) = (ctx.draws.range(0.1, 0.5), ctx.draws.range(0.0, TAU));
    let g = b.glands[usize::from(left)];
    let c = [
        g[0] + out * b.gland[0] * angle.cos(),
        (g[1] + out * b.gland[1] * angle.sin()).min(b.wall - radius),
        g[2],
    ];
    let host = [FIBROGLANDULAR, FAT];
    mark(ctx.scene, BREAST_CANCER, &host, vec![solid(c, [radius; 3])]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    let side = if left { "left" } else { "right" };
    put(ctx.record, "side", Rec::S(side.into()));
    Ok(())
}
