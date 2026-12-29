//! Masses between the skull and the brain: a meningioma on the dura and a subdural haematoma. The skull and the
//! scalp stay where they are, and the brain is pushed inwards. Sizes and places are assumptions but for the
//! median diameter of 28.5 mm in 10.1002/brb3.2769, which lies in the drawn range.

use super::brain::{Brain, INTRACRANIAL};
use super::draw::{Rec, floats, put};
use super::late::MENINGIOMA;
use super::shape::{Con, Prim, Warp, mask};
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
    put(ctx.record, "displacement_mm", Rec::F(warp.amp));
    Ok(())
}

/// Paint `state` over `tissues`.
pub(super) fn mark(ctx: &mut Ctx, state: u8, tissues: &[u8], cons: Vec<Con>) {
    ctx.scene.push(Prim {
        tissue: None,
        state: Some(state),
        over: mask(tissues),
        cons,
    });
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
        mark(ctx, OEDEMA, &[WHITE], vec![ball(1.5 * radius), within]);
    }
    mark(ctx, MENINGIOMA, &INTRACRANIAL, vec![ball(radius), within]);
    let warp = Warp {
        centre: c,
        radius,
        amp: PUSHED * radius,
        width: 2.2 * radius,
    };
    ctx.course.agent |= ctx.spec.contrast_agent;
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    put(ctx.record, "oedema", Rec::S(yes(swollen)));
    put(
        ctx.record,
        "contrast_agent",
        Rec::S(yes(ctx.spec.contrast_agent)),
    );
    push_aside(ctx, "meningioma", warp)
}

pub(super) fn yes(v: bool) -> String {
    if v { "yes" } else { "no" }.into()
}

/// Where the hemispheres end below, mm.
const FLOOR: f64 = -48.0;

/// Blood between the dura and the brain of one side, above the tentorium: a crescent, as thick over the whole side as the brain has
/// shifted, that thins out towards the midline.
pub(super) fn subdural(ctx: &mut Ctx) -> Result<()> {
    let b = brain(ctx, "subdural_haematoma")?;
    let severity = ctx.severity(0.1, 0.9);
    let drawn = ctx.draws.below(STAGES.len());
    let given = ctx.spec.stage.as_ref();
    let stage = given.and_then(|s| STAGES.iter().position(|k| k == s));
    let stage = stage.unwrap_or(drawn);
    let side = ctx.draws.side();
    let thick = 5.0 + 15.0 * severity;
    let skull = b.inner_skull;
    let far = 6.0 * skull[0];
    let warp = Warp {
        centre: [side * (skull[0] + far), 0.0, 0.0],
        radius: far,
        amp: thick,
        width: 3.2 * skull[0],
    };
    let within = Con::In {
        c: [0.0; 3],
        a: skull,
        rot: 0.0,
    };
    let beyond = Con::Out {
        c: [-side * thick, 0.0, 0.0],
        a: skull,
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
    mark(ctx, bleeding(stage), &over, bounds);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "stage", Rec::S(STAGES[stage].into()));
    put(ctx.record, "side", Rec::S(sided(side)));
    put(ctx.record, "thickness_mm", Rec::F(thick));
    let middle = 1.0 - skull[0] / warp.width;
    put(
        ctx.record,
        "midline_shift_mm",
        Rec::F(thick * middle * middle),
    );
    push_aside(ctx, "subdural_haematoma", warp)
}

pub(super) fn sided(side: f64) -> String {
    if side > 0.0 {
        "positive_x"
    } else {
        "negative_x"
    }
    .into()
}
