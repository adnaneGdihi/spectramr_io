//! The male pelvis as a volume: a gland with its zones, capsule and urethra between bladder and pelvic floor.

use super::change::Change;
use super::pelvis::{self, Frame};
use super::tissues::*;
use super::{PELVIS_DRAWS, Pose, abdomen, gut, place, rod};
use crate::core::error::{Error, Result};
use crate::patient::body::*;
use crate::patient::draw::{Draws, Rec, Record, floats, put};
use crate::patient::prostate::Prostate;
use crate::patient::shape::{Scene, mask};
use crate::patient::structure::LIGAMENT;
use crate::patient::tissue::*;
use crate::patient::{Anat, Ctx, Phase, Spec, detail, sizes};

/// The plain gland holds some 50 ml; without a man's age the mean here is some 32 ml, between the 19 ml of a man
/// of 18 and the 41 ml of one of 89 (10.1111/bju.70169).
const GLAND: f64 = 0.86;

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    phase: Phase,
    spec: &Spec,
    change: &Change,
) -> Result<Prostate> {
    // The draws of the plain pelvis, in its order.
    let size = dr.range(0.95, 1.05);
    let fat = dr.range(16.0, 28.0);
    let known = if spec.gland.is_some() { 1.0 } else { GLAND };
    let gland = dr.range(0.9, 1.15) * sizes::gland(spec)? * known;
    let growth = dr.range(0.55, 0.72);
    let full = dr.range(0.85, 1.15);
    let gas = dr.range(0.6, 1.0);
    let breath = Breath::new(dr.range(6.0, 15.0), phase);
    let mut own = Draws::own(spec.seed, PELVIS_DRAWS);
    let f = Frame {
        size,
        fat,
        lift: breath.lift(),
        up: 0.0,
        joined: detail::has(spec, detail::JOINED),
    };
    pelvis::draw(scene, &f);
    pelvis::rectum(scene, &f, 0.0, gas);

    let plain = [26.0, 18.0, 24.0].map(|v| v * gland);
    let zone = [1.1 * growth * plain[0], growth * plain[1], 0.8 * plain[2]];
    let volume = |a: [f64; 3]| a.iter().product::<f64>();
    let k = change.inner_gland;
    // The outer gland keeps its volume about a larger inner one.
    let more = (1.0 + (k.powi(3) - 1.0) * volume(zone) / volume(plain)).cbrt();
    let axes = plain.map(|v| v * more);
    let inner = zone.map(|v| v * k);
    // The apex stays on the pelvic floor and the back on the rectum.
    let centre = [0.0, 6.0 - (axes[1] - plain[1]), axes[2] - plain[2]];
    let top = centre[2] + axes[2];

    let soft = mask(&[FAT, MUSCLE]);
    let bladder = [40.0, 30.0, 27.0].map(|v| v * full);
    let c = [0.0, -24.0, top + 0.8 * bladder[2]];
    let loops = [
        (112.0, -30.0),
        (124.0, 0.0),
        (138.0, -40.0),
        (152.0, -14.0),
        (168.0, -44.0),
    ];
    if f.joined {
        abdomen::bowel_below(scene, spec, f.cavity(), &breath, pelvis::BELOW);
    } else {
        gut::loops(scene, size, f.cavity(), 0.0, &loops);
    }
    let about = soft | mask(&[BOWEL, FLUID]);
    let wall = 3.0;
    scene.paint(MUSCLE, about, vec![solid(c, bladder.map(|v| v + wall))]);
    scene.paint(URINE, mask(&[MUSCLE]), vec![solid(c, bladder)]);
    pelvis::sling(scene, &f);

    // Seminal vesicles and the ends of the seminal ducts, behind the bladder.
    for side in [-1.0, 1.0] {
        let tilt = own.range(0.15, 0.4);
        let c = [side * 23.0, centre[1] + 0.75 * axes[1], top + 5.0];
        let bag = Pose::new(c, [side, 0.1, tilt], 0.0).solid([0.0; 3], [7.5, 6.5, 20.0]);
        scene.paint(SEMINAL, soft | mask(&[URINE]), vec![bag]);
        let duct = rod(
            [side * 26.0, c[1] - 6.0, top + 24.0],
            [side * 4.0, c[1], top - 1.0],
            [2.5, 3.0],
        );
        scene.paint(SEMINAL, soft, vec![duct]);
    }
    let organ = soft | mask(&[URINE, SEMINAL]);
    let rind = 0.9;
    scene.paint(LIGAMENT, organ, vec![solid(centre, axes)]);
    let within = solid(centre, axes.map(|v| v - rind));
    scene.paint(PERIPHERAL, mask(&[LIGAMENT]), vec![within]);
    let inner_centre = [0.0, centre[1] - 0.28 * axes[1], centre[2] + 0.06 * axes[2]];
    let outer = mask(&[PERIPHERAL]);
    scene.paint(TRANSITION, outer, vec![solid(inner_centre, inner)]);
    // The central zone narrows from the base to the opening of the ducts.
    let [_, y, z] = centre;
    let base = [0.0, y + 0.38 * axes[1], z + 0.75 * axes[2]];
    let mouth = [0.0, y + 0.1 * axes[1], z];
    scene.paint(
        TRANSITION,
        outer,
        vec![rod(base, mouth, [0.42 * axes[0], 2.0])],
    );
    let gland_all = mask(&[PERIPHERAL, TRANSITION]);
    let front = solid(
        [0.0, y - 0.95 * axes[1], z],
        [0.45 * axes[0], 0.28 * axes[1], 0.8 * axes[2]],
    );
    scene.paint(MUSCLE, gland_all, vec![front]);
    let neck = [0.0, y - 0.35 * axes[1], top];
    let apex = [0.0, y - 0.05 * axes[1], z - axes[2]];
    let bulb = [0.0, -12.0, -48.0];
    let path = [(neck, mouth), (mouth, apex), (apex, bulb)];
    let along = gland_all | mask(&[LIGAMENT, FAT]);
    for (from, to) in path {
        scene.paint(MUSCLE, along, vec![rod(from, to, [3.2, 3.2])]);
    }
    for (from, to) in path {
        scene.paint(URINE, mask(&[MUSCLE]), vec![rod(from, to, [0.9, 0.9])]);
    }
    // Neurovascular bundles behind and beside the gland, and the veins in front of it.
    for side in [-1.0, 1.0] {
        let [x, y] = [side * 0.78 * axes[0], centre[1] + 0.78 * axes[1]];
        for (dx, dy) in [(1.0, 1.0), (4.0, -1.5)] {
            let [x, y] = [x + side * dx, y + dy];
            let run = rod([x, y, -plain[2]], [x, y + 2.0, top + 6.0], [1.4, 1.6]);
            scene.paint(BLOOD, mask(&[FAT]), vec![run]);
        }
    }
    let veins = solid([0.0, y - axes[1] - 2.0, -0.5 * plain[2]], [14.0, 4.0, 13.0]);
    scene.paint(BLOOD, mask(&[FAT]), vec![veins]);

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "gland_axes_mm", floats(&axes));
    Ok(Prostate {
        centre,
        gland: axes,
        inner_centre,
        inner,
    })
}

/// Nodules of both kinds in a transition zone that `change` has enlarged; a middle lobe lifts the bladder from a
/// severity of 0.5.
pub fn hyperplasia(ctx: &mut Ctx) -> Result<()> {
    let Anat::Prostate(p) = ctx.anat else {
        let why = "patient_twin: benign_hyperplasia needs a prostate";
        return Err(Error::Runtime(why.into()));
    };
    let severity = ctx.severity(0.2, 1.0);
    let lobe = if severity >= 0.5 {
        6.0 + 8.0 * severity
    } else {
        0.0
    };
    if lobe > 0.0 {
        let c = [
            0.0,
            p.centre[1] - 0.1 * p.gland[1],
            p.centre[2] + p.gland[2] + 0.2 * lobe,
        ];
        let over = [URINE, MUSCLE, FAT, PERIPHERAL, LIGAMENT];
        let ball = solid(c, [1.1 * lobe, lobe, lobe]);
        ctx.scene.paint(TRANSITION, mask(&over), vec![ball]);
    }
    let mut taken = Vec::new();
    let count = 10 + (22.0 * severity) as usize;
    for n in 0..count {
        let share = 1.0 - n as f64 / count as f64;
        let radius = 2.0 + (2.5 + 5.5 * severity) * share;
        let boxed = (p.inner_centre, p.inner);
        let found = place(
            &mut ctx.draws,
            ctx.scene,
            &[TRANSITION],
            boxed,
            (radius, 0.7),
            &taken,
        );
        taken.extend(found.map(|c| (c, radius)));
    }
    for (n, &(c, radius)) in taken.iter().enumerate() {
        let state = [GLANDULAR_NODULE, STROMAL_NODULE][n % 2];
        mark(ctx.scene, state, &[TRANSITION], vec![solid(c, [radius; 3])]);
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "nodules", Rec::I(taken.len() as i64));
    put(ctx.record, "middle_lobe_mm", Rec::F(2.0 * lobe));
    Ok(())
}
