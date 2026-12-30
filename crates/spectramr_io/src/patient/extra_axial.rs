//! Masses between the skull and the brain: a meningioma on the dura and a subdural haematoma. The skull and the
//! scalp stay where they are, and the brain is pushed inwards. Sizes and places are assumptions but for the
//! median diameter of 28.5 mm in 10.1002/brb3.2769, which lies in the drawn range.

use super::body::mark;
use super::brain::{Brain, INTRACRANIAL};
use super::draw::{Rec, Record, floats, put, sided, yes};
use super::late::MENINGIOMA;
use super::shape::{Con, Warp};
use super::tissue::*;
use super::true_brain::above;
use super::vascular::{STAGES, bleeding};
use super::{Anat, Ctx, refuse};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

/// The tissues of a head that a mass in it does not move.
const RIGID: [u8; 5] = [FAT, BONE, MUSCLE, MARROW, super::body::GAS];
/// The tissue at the edge of a meningioma lay at this share of its radius nearer to the skull.
const PUSHED: f64 = 0.55;
/// The push ends so many radii further on, so that a large meningioma shifts the midline and a small one does not.
const REACH: f64 = 3.4;

pub(super) fn brain<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Brain> {
    match ctx.anat {
        Anat::Brain(b) => Ok(b),
        _ => Err(Error::Runtime(format!(
            "patient_twin: {name} needs a brain"
        ))),
    }
}

/// Give the brain the displacement `warp` of `name`, unless another disease has done so.
pub(super) fn push_aside(ctx: &mut Ctx, name: &str, warp: Warp) -> Result<()> {
    if ctx.scene.warp != Warp::default() {
        return refuse(format!(
            "{name} and another disease both push tissue aside, and one patient has one mass effect"
        ));
    }
    ctx.scene.warp = warp;
    record_push(ctx.record, warp);
    Ok(())
}

/// Record how far `warp` moves tissue at most, and how far it moves the plane between the hemispheres in the reference slice.
pub(super) fn record_push(record: &mut Record, warp: Warp) {
    let shift = (-12..=12)
        .map(|i| warp.carried([0.0, 5.0 * f64::from(i), 0.0])[0].abs())
        .fold(0.0, f64::max);
    put(record, "displacement_mm", Rec::F(warp.amp));
    put(record, "midline_shift_mm", Rec::F(shift));
}

/// A solid mass with a broad base on the dura of the convexity.
pub(super) fn meningioma(ctx: &mut Ctx) -> Result<()> {
    let b = brain(ctx, "meningioma")?;
    let severity = ctx.severity(0.1, 0.9);
    let side = ctx.draws.side();
    let angle = ctx.draws.range(-1.1, 0.9);
    let phase = ctx.draws.range(0.0, TAU);
    let swollen = ctx.draws.unit() < 0.4;
    let radius = 8.0 + 17.0 * severity;
    let skull = b.inner_skull;
    let c = [side * skull[0] * angle.cos(), skull[1] * angle.sin(), 0.0];
    let within = Con::In {
        c: [0.0; 3],
        a: skull,
        rot: 0.0,
    };
    let ball = |r: f64| Con::Folded {
        c,
        a: [r; 3],
        depth: 0.08,
        count: 5.0,
        phase,
        sharp: 1.0,
    };
    ctx.scene.hold(&RIGID);
    if swollen {
        mark(
            ctx.scene,
            OEDEMA,
            &[WHITE],
            vec![ball(1.5 * radius), within],
        );
    }
    mark(
        ctx.scene,
        MENINGIOMA,
        &INTRACRANIAL,
        vec![ball(radius), within],
    );
    let warp = Warp {
        centre: c,
        radius,
        amp: PUSHED * radius,
        width: REACH * radius,
    };
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    put(ctx.record, "oedema", yes(swollen));
    ctx.take_agent();
    push_aside(ctx, "meningioma", warp)
}

/// Where the hemispheres end below, mm.
const FLOOR: f64 = -48.0;
/// The inner face of the crescent is so much flatter than the skull.
const ENDS: f64 = 1.25;

/// The thinnest haematoma, mm, and the severity from which on the thickness follows the drawn range.
const THIN: f64 = 2.0;
const DRAWN_FROM: f64 = 0.1;

/// The thickness of a subdural haematoma, mm: no patient is drawn below [`DRAWN_FROM`], where it goes on to a thin layer.
fn thickness(severity: f64) -> f64 {
    let drawn = |s: f64| 5.0 + 15.0 * s;
    if severity >= DRAWN_FROM {
        return drawn(severity);
    }
    THIN + (drawn(DRAWN_FROM) - THIN) * severity / DRAWN_FROM
}

/// Blood between the dura and the brain of one side, above the tentorium: a crescent that ends before the midline.
/// Its volume and the shift of the midline follow 10.1007/s00062-022-01162-1 (0.8 mm for every 10 ml).
pub(super) fn subdural(ctx: &mut Ctx) -> Result<()> {
    let b = brain(ctx, "subdural_haematoma")?;
    let severity = ctx.severity(DRAWN_FROM, 0.9);
    let stage = ctx.stage(&STAGES);
    let side = ctx.draws.side();
    let thick = thickness(severity);
    let skull = b.inner_skull;
    let far = 1.5 * skull[0];
    let warp = Warp {
        centre: [side * (skull[0] + far), 0.0, 0.0],
        radius: far,
        amp: thick,
        width: 3.6 * skull[0],
    };
    let within = Con::In {
        c: [0.0; 3],
        a: skull,
        rot: 0.0,
    };
    let beyond = Con::Out {
        c: [-side * thick, 0.0, 0.0],
        a: [skull[0], ENDS * skull[1], ENDS * skull[2]],
        rot: 0.0,
    };
    let one_side = Con::Half {
        nx: -side,
        ny: 0.0,
        d: 0.0,
    };
    ctx.scene.hold(&RIGID);
    let over = [CSF, CORTEX, WHITE];
    // The tentorium falls from the back of the skull to its middle, and the hemispheres end at the floor.
    let tentorium = Con::Plane {
        n: [0.0, 0.336, -0.942],
        d: 42.4,
    };
    let bounds = vec![within, beyond, one_side, tentorium, above(FLOOR)];
    mark(ctx.scene, bleeding(stage), &over, bounds);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "stage", Rec::S(STAGES[stage].into()));
    put(ctx.record, "side", sided(side));
    put(ctx.record, "thickness_mm", Rec::F(thick));
    push_aside(ctx, "subdural_haematoma", warp)
}
