//! The analytic prostate: an axial pelvis at the base of the gland, below the bladder and in front of a
//! rectum that holds gas. Breathing lifts the belly wall only.

use super::body::*;
use super::draw::{Draws, Rec, Record, floats, put};
use super::shape::{Scene, mask};
use super::tissue::*;
use super::torso::male;
use super::{Anat, Before, Ctx, Phase, Spec, detail, sizes};
use crate::core::error::{Error, Result};

pub struct Prostate {
    pub centre: [f64; 3],
    pub gland: [f64; 3],
    /// Centre and semi-axes of the transition zone.
    pub inner_centre: [f64; 3],
    pub inner: [f64; 3],
}

pub fn build(
    dr: &mut Draws,
    scene: &mut Scene,
    record: &mut Record,
    phase: Phase,
    (spec, before): (&Spec, Before),
) -> Result<Prostate> {
    if detail::has(spec, detail::TRUE_SHAPE) {
        return male::build(dr, scene, record, phase, spec, &before.change);
    }
    let size = dr.range(0.95, 1.05);
    let fat = dr.range(16.0, 28.0);
    let gland = dr.range(0.9, 1.15) * sizes::gland(spec)?;
    let growth = dr.range(0.55, 0.72);
    let full = dr.range(0.85, 1.15);
    let gas = dr.range(0.6, 1.0);
    let breath = Breath::new(dr.range(6.0, 15.0), phase);

    let semi = [158.0 * size + fat, 92.0 * size + fat];
    trunk(scene, semi, fat, 9.0, breath.lift());
    let soft = mask(&[FAT]);
    let limb = mask(&[FAT, MUSCLE]);
    for side in [-1.0, 1.0] {
        let x = |v: f64| side * v * size;
        scene.paint(MUSCLE, soft, vec![column(x(84.0), 64.0, 66.0, 26.0)]);
        scene.paint(MUSCLE, soft, vec![column(x(112.0), -34.0, 34.0, 26.0)]);
        scene.paint(MUSCLE, soft, vec![column(x(52.0), 4.0, 10.0, 34.0)]);
        // The socket, then the femoral head in it.
        bone(scene, limb, [x(92.0), -4.0], [34.0, 34.0], 2.0);
        let hip = mask(&[BONE, MARROW]);
        scene.paint(CARTILAGE, hip, vec![column(x(98.0), -4.0, 27.0, 27.0)]);
        bone(
            scene,
            mask(&[CARTILAGE]),
            [x(98.0), -4.0],
            [25.0, 25.0],
            1.5,
        );
        bone(scene, limb, [x(20.0), -64.0], [20.0, 9.0], 1.5);
    }
    bone(scene, limb, [0.0, 80.0 * size], [16.0, 8.0], 1.5);

    let centre = [0.0, 6.0, 0.0];
    let axes = [26.0 * gland, 18.0 * gland, 24.0 * gland];
    let bladder = solid([0.0, -30.0 * full, 16.0], [36.0 * full, 21.0 * full, 28.0]);
    scene.paint(
        MUSCLE,
        soft,
        vec![solid(
            [0.0, -30.0 * full, 16.0],
            [39.0 * full, 24.0 * full, 31.0],
        )],
    );
    scene.paint(URINE, mask(&[MUSCLE]), vec![bladder]);
    scene.paint(PERIPHERAL, limb | mask(&[URINE]), vec![solid(centre, axes)]);
    let inner_centre = [0.0, 6.0 - 0.28 * axes[1], 0.0];
    let inner = [growth * 1.1 * axes[0], growth * axes[1], 0.8 * axes[2]];
    scene.paint(
        TRANSITION,
        mask(&[PERIPHERAL]),
        vec![solid(inner_centre, inner)],
    );
    // The rectum lies against the gland; most of it is gas.
    let back = centre[1] + axes[1];
    let rectum = [0.0, back + 15.5, 0.0];
    scene.paint(BOWEL, limb, vec![solid(rectum, [17.0, 14.0, 70.0])]);
    scene.paint(
        GAS,
        mask(&[BOWEL]),
        vec![solid(rectum, [14.0 * gas, 11.0 * gas, 60.0])],
    );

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

/// One focus halfway between the transition zone and the capsule, behind or beside it.
pub fn cancer(ctx: &mut Ctx) -> Result<()> {
    let Anat::Prostate(p) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: cancer needs a prostate".into(),
        ));
    };
    let severity = ctx.severity(0.1, 1.0);
    let radius = 4.0 + 6.0 * severity;
    // From straight back towards either side.
    let angle = ctx.draws.side() * ctx.draws.range(20.0, 65.0f64).to_radians();
    let (sn, cs) = angle.sin_cos();
    // The section of each zone with the reference slice.
    let rim = |c: [f64; 3], a: [f64; 3]| {
        let wide = (1.0 - (c[2] / a[2]).powi(2)).max(0.0).sqrt();
        [c[0] + a[0] * wide * sn, c[1] + a[1] * wide * cs]
    };
    let (o, i) = (rim(p.centre, p.gland), rim(p.inner_centre, p.inner));
    let c = [(o[0] + i[0]) / 2.0, (o[1] + i[1]) / 2.0, 0.0];
    mark(
        ctx.scene,
        PROSTATE_CANCER,
        &[PERIPHERAL],
        vec![solid(c, [radius; 3])],
    );
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    Ok(())
}
