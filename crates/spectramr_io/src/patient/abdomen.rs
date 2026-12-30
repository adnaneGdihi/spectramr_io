//! The analytic abdomen: an axial slice through liver, spleen and both kidneys. Breathing carries
//! each organ towards the feet by its own share of the liver's excursion and lifts the belly. The
//! bowel does not move by itself.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::heart::spine;
use super::shape::{Con, Scene, mask};
use super::tissue::*;
use super::torso::abdomen::{self as solid_abdomen, Organs};
use super::{Anat, Before, Ctx, Phase, Spec, detail, pancreas};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

pub struct Abdomen {
    /// Centre and semi-axes of the right lobe at the drawn phase.
    pub liver: [f64; 3],
    pub liver_axes: [f64; 3],
    /// What an abdomen of a true shape has beside it.
    pub organs: Option<Box<Organs>>,
}

/// Shares of the liver's excursion.
const KIDNEY: f64 = 0.75;
const LEFT_ORGANS: f64 = 0.85;

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    z: f64,
    phase: Phase,
    (spec, before): (&Spec, Before),
) -> Abdomen {
    if detail::has(spec, detail::TRUE_SHAPE) {
        return solid_abdomen::build(dr, scene, record, z, phase, spec, &before.change);
    }
    let size = dr.range(0.94, 1.06);
    let fat = dr.range(12.0, 26.0);
    let organ = dr.range(0.93, 1.05);
    let breath = Breath::new(dr.range(6.0, 15.0), phase);
    let gas = dr.range(0.0, 0.5);
    let turn = dr.range(0.0, TAU);

    let semi = [160.0 * size + fat, 100.0 * size + fat];
    let cavity = trunk(scene, semi, fat, 12.0, breath.lift());
    let free = mask(&[FAT]);
    spine(scene, 46.0 * size);
    for x in [-34.0, 34.0] {
        scene.paint(MUSCLE, free, vec![cavity, column(x, 46.0, 12.0, 16.0)]);
    }
    // Right and left lobe, with the portal vein and two hepatic veins.
    let liver = breath.carry([-74.0 * size, -10.0, 8.0], 1.0);
    let axes = [68.0 * organ, 60.0 * organ, 80.0];
    let left = breath.carry([-12.0, -46.0 * size, 14.0], 1.0);
    scene.paint(LIVER, free, vec![cavity, solid(liver, axes)]);
    scene.paint(
        LIVER,
        free,
        vec![cavity, solid(left, [48.0 * organ, 25.0, 50.0])],
    );
    for (x, y, along, across, rot) in [
        (34.0, 2.0, 20.0, 4.5, 0.3),
        (6.0, -22.0, 22.0, 2.4, 0.9),
        (-14.0, 14.0, 20.0, 2.2, -0.5),
    ] {
        let vein = Con::In {
            c: [liver[0] + x, liver[1] + y, liver[2] - 8.0],
            a: [along, across, 14.0],
            rot,
        };
        scene.paint(BLOOD, mask(&[LIVER]), vec![vein]);
    }
    let spleen = breath.carry([104.0 * size, 20.0, 10.0], LEFT_ORGANS);
    scene.paint(
        SPLEEN,
        free,
        vec![cavity, solid(spleen, [24.0, 42.0 * organ, 50.0])],
    );
    // Kidneys: cortex, the pyramids as a folded core, and the fat of the sinus.
    for x in [-62.0, 62.0] {
        let c = breath.carry([x * size, 36.0, 0.0], KIDNEY);
        let r = [25.0 * organ, 30.0 * organ, 54.0];
        let over = mask(&[FAT, LIVER, SPLEEN, MUSCLE]);
        scene.paint(RENAL_CORTEX, over, vec![cavity, solid(c, r)]);
        let core = Con::Folded {
            c,
            a: r.map(|v| 0.76 * v),
            depth: 0.4,
            count: 7.0,
            phase: turn,
            sharp: 1.0,
        };
        scene.paint(RENAL_MEDULLA, mask(&[RENAL_CORTEX]), vec![core]);
        let sinus = [c[0] - 5.0 * x.signum(), c[1], c[2]];
        let kidney = mask(&[RENAL_CORTEX, RENAL_MEDULLA]);
        scene.paint(FAT, kidney, vec![solid(sinus, [9.0, 11.0, 26.0])]);
    }
    scene.paint(BLOOD, free, vec![column(9.0, 18.0, 9.0, 9.0)]);
    scene.paint(BLOOD, free, vec![column(-15.0, 20.0, 11.0, 9.0)]);
    // Stomach and colon; the gas lies on top of what they hold.
    for (x, y, r) in [
        (52.0, -36.0, [32.0, 26.0, 36.0]),
        (96.0, -36.0, [16.0, 17.0, 45.0]),
    ] {
        let c = breath.carry([x * size, y * size, 4.0], LEFT_ORGANS);
        scene.paint(BOWEL, free, vec![cavity, solid(c, r)]);
        let inner = solid(c, r.map(|v| v - 3.0));
        let level = anterior(c[1] + (gas - 0.4) * r[1]);
        scene.paint(GAS, mask(&[BOWEL]), vec![cavity, inner, level]);
    }

    put(record, "body_size", Rec::F(size));
    put(record, "subcutaneous_fat_mm", Rec::F(fat));
    put(record, "breathing_mm", Rec::F(breath.amplitude));
    put(record, "liver_centre_mm", floats(&liver));
    if detail::has(spec, detail::PANCREAS) {
        pancreas::add(spec.seed, scene, record, &breath);
    }
    Abdomen {
        liver,
        liver_axes: axes,
        organs: None,
    }
}

fn liver_of<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Abdomen> {
    match ctx.anat {
        Anat::Abdomen(a) => Ok(a),
        _ => Err(Error::Runtime(format!(
            "patient_twin: {name} needs an abdomen"
        ))),
    }
}

/// One ball in the right lobe that moves with it, on the reference slice at end-expiration.
pub fn lesion(ctx: &mut Ctx) -> Result<()> {
    let a = liver_of(ctx, "liver_lesion")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 6.0 + 16.0 * severity;
    // Forward or to the side: the right kidney lies behind.
    let angle = ctx.draws.range(0.9, 1.9) * TAU / 2.0;
    let out = ctx.draws.range(0.1, 0.5);
    // The liver sits 8 mm above the reference slice at rest.
    let c = [
        a.liver[0] + out * a.liver_axes[0] * angle.cos(),
        a.liver[1] + out * a.liver_axes[1] * angle.sin(),
        a.liver[2] - 8.0,
    ];
    mark(
        ctx.scene,
        LIVER_LESION,
        &[LIVER, BLOOD],
        vec![solid(c, [radius; 3])],
    );
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    Ok(())
}

/// Fat throughout the liver: `fat_fraction` of its proton density has the relaxation and the
/// chemical shift of fat. A cell holds one species, so the patient has two tables.
pub fn fatty(ctx: &mut Ctx) -> Result<()> {
    liver_of(ctx, "fatty_liver")?;
    let severity = ctx.severity(0.1, 1.0);
    let fraction = 0.05 + 0.30 * severity;
    mark(ctx.scene, FATTY_LIVER, &[LIVER], vec![]);
    ctx.course.fat_fraction = Some(fraction);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "fat_fraction", Rec::F(fraction));
    Ok(())
}
