//! Further diseases of the knee and the shoulder: a worn joint, oedema of the marrow, fluid in the joint and a torn
//! labrum. Sizes and places are assumptions. The space of a worn joint keeps its width.

use super::body::mark;
use super::cartilage::band;
use super::draw::{Rec, floats, put};
use super::knee::Knee;
use super::late::*;
use super::shape::{Con, turn};
use super::shoulder::ball;
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};
use std::f64::consts::FRAC_PI_2;

fn knee<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Knee> {
    match ctx.anat {
        Anat::Knee(k) => Ok(k),
        _ => Err(Error::Runtime(format!("patient_twin: {name} needs a knee"))),
    }
}

/// Fluid in the pouch above the kneecap, `grade` 0 to 1.
fn pouch(ctx: &mut Ctx, k: &Knee, grade: f64) {
    let c = [
        k.femur[0] - k.femur_radius - 2.0,
        k.femur[1] - 24.0,
        k.condyle_z,
    ];
    let fluid = Con::Turned {
        c,
        a: [2.5 + 6.5 * grade, 14.0 + 14.0 * grade, 12.0 + 8.0 * grade],
        q: turn([0.0, 0.0, 1.0], -0.12),
        within: true,
    };
    mark(ctx.scene, EFFUSION, &[FAT, MUSCLE, FLUID], vec![fluid]);
    put(ctx.record, "effusion_centre_mm", floats(&c));
}

pub(super) fn effusion(ctx: &mut Ctx) -> Result<()> {
    let k = knee(ctx, "effusion")?;
    let severity = ctx.severity(0.1, 1.0);
    pouch(ctx, k, severity);
    put(ctx.record, "severity", Rec::F(severity));
    Ok(())
}

/// Water in the marrow under the cartilage of the femur or of the tibia, without an edge of bone around it.
pub(super) fn oedema(ctx: &mut Ctx) -> Result<()> {
    let k = knee(ctx, "marrow_oedema")?;
    let severity = ctx.severity(0.1, 1.0);
    let in_femur = ctx.draws.unit() < 0.6;
    let r = 7.0 + 10.0 * severity;
    let x = k.femur[0] + ctx.draws.range(-5.0, 5.0);
    let top = k.tibia[1] + k.tibia_radius;
    let y = if in_femur {
        k.femur[1] + 0.7 * k.femur_radius
    } else {
        top + 5.0
    };
    let c = [x, y, k.condyle_z];
    let cloud = Con::Folded {
        c,
        a: [r, 0.8 * r, 0.8 * r],
        depth: 0.2,
        count: 5.0,
        phase: x,
        sharp: 1.0,
    };
    mark(ctx.scene, BONE_OEDEMA, &[MARROW], vec![cloud]);
    put(ctx.record, "severity", Rec::F(severity));
    put(
        ctx.record,
        "bone",
        Rec::S(if in_femur { "femur" } else { "tibia" }.into()),
    );
    put(ctx.record, "centre_mm", floats(&c));
    put(ctx.record, "width_mm", Rec::F(2.0 * r));
    Ok(())
}

/// Thin cartilage where femur and tibia meet, spurs at the edges of both, cysts in the tibia, and fluid.
pub(super) fn arthritis(ctx: &mut Ctx) -> Result<()> {
    let k = knee(ctx, "osteoarthritis")?;
    let severity = ctx.severity(0.1, 1.0);
    let lost = 0.2 + 0.8 * severity;
    let long = 14.0 + 20.0 * severity;
    let (rf, tf, rt, tt) = (
        k.femur_radius,
        k.femur_cartilage,
        k.tibia_radius,
        k.tibia_cartilage,
    );
    for (c, inner, outer, gone) in [
        (k.femur, rf, rf + tf, (rf + tf * (1.0 - lost), rf + tf)),
        (k.tibia, rt - tt, rt, (rt - tt, rt - tt * (1.0 - lost))),
    ] {
        mark(
            ctx.scene,
            WORN,
            &[CARTILAGE],
            band(c, inner, outer, FRAC_PI_2, 1.5 * long),
        );
        mark(
            ctx.scene,
            WORN_OFF,
            &[CARTILAGE],
            band(c, gone.0, gone.1, FRAC_PI_2, long),
        );
    }
    let top = k.tibia[1] + rt;
    let spur = 1.5 + 3.5 * severity;
    for s in [-1.0, 1.0] {
        for (x, y) in [(23.5, top - 1.5), (0.97 * rf, k.femur[1] + 0.35 * rf)] {
            let edge = ball([k.femur[0] + s * x, y, k.condyle_z], spur);
            mark(ctx.scene, OSTEOPHYTE, &[FAT, MUSCLE, FLUID], vec![edge]);
        }
    }
    let count = 1 + (2.0 * severity).round() as usize;
    for i in 0..count {
        let r = (1.5 + 2.5 * severity) * ctx.draws.range(0.7, 1.0);
        let x = k.tibia[0] + [0.0, -8.0, 8.0][i] + ctx.draws.range(-2.0, 2.0);
        let cyst = ball([x, top + 2.2 + r, k.condyle_z], r);
        mark(ctx.scene, CYST, &[MARROW], vec![cyst]);
    }
    pouch(ctx, k, 0.7 * severity);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "cartilage_lost", Rec::F(lost));
    put(ctx.record, "cysts", Rec::I(count as i64));
    put(ctx.record, "osteophyte_mm", Rec::F(spur));
    Ok(())
}

/// Fluid in a cleft through the upper labrum of the shoulder.
pub(super) fn labrum(ctx: &mut Ctx) -> Result<()> {
    let Anat::Shoulder(s) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: labral_tear needs a shoulder".into(),
        ));
    };
    let severity = ctx.severity(0.1, 1.0);
    let c = s.labrum;
    let cleft = Con::Turned {
        c,
        a: [5.0, 0.6 + 0.8 * severity, 4.0 + 9.0 * severity],
        q: turn([0.0, 0.0, 1.0], ctx.draws.range(-0.5, 0.2)),
        within: true,
    };
    mark(ctx.scene, LABRAL_TEAR, &[MENISCUS], vec![cleft]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "centre_mm", floats(&c));
    put(ctx.record, "length_mm", Rec::F(8.0 + 18.0 * severity));
    Ok(())
}
