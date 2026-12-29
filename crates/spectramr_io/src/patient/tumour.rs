//! A brain tumour with separate necrotic core, enhancing rim and vasogenic oedema (which follows
//! white and deep grey matter). Mass effect is a radial displacement of the surrounding tissue
//! that decays to zero before the skull. Contrast agent acts through the rim's T1 only.

use super::brain::INTRACRANIAL;
use super::draw::{Rec, floats, put};
use super::shape::{Con, Prim, Warp, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

/// Radius of the largest tumour, and the least room between a tumour and the skull, mm.
const LARGEST: f64 = 25.0;
const MARGIN: f64 = 8.0;

pub fn apply(ctx: &mut Ctx) -> Result<()> {
    let Anat::Brain(brain) = ctx.anat else {
        return Err(Error::Runtime("patient_twin: tumour needs a brain".into()));
    };
    let severity = ctx
        .spec
        .severity
        .unwrap_or_else(|| ctx.draws.range(0.1, 0.9));
    let diameter = 15.0 + 35.0 * severity;
    let radius = diameter / 2.0;
    let side = ctx.draws.side();
    let skull = brain.inner_skull;
    let narrow = skull[0].min(skull[1]);
    // A place has room for the largest tumour, so that severity does not choose it; a small head has less.
    let need = (LARGEST + MARGIN).min(0.6 * narrow);
    let mut found = None;
    for _ in 0..2000 {
        let c = [
            side * ctx.draws.range(14.0, 36.0),
            ctx.draws.range(-45.0, 30.0),
            0.0,
        ];
        // A lower bound of the distance to the inner skull.
        let q = (c[0] / skull[0]).hypot(c[1] / skull[1]);
        let room = (1.0 - q) * narrow;
        let tissue = ctx.scene.eval(c).0;
        if room >= need && (tissue == WHITE || tissue == DEEP) {
            found = Some((c, room));
            break;
        }
    }
    let Some((centre, room)) = found.filter(|f| f.1 >= radius + MARGIN) else {
        return Err(Error::Runtime(format!(
            "patient_twin: no room for a {diameter:.0} mm tumour"
        )));
    };
    let spread = 5.0 + 12.0 * ctx.draws.unit();
    let phase = ctx.draws.range(0.0, TAU);
    let blob = |r: f64, depth: f64, count: f64, shift: f64| {
        vec![Con::Folded {
            c: centre,
            a: [r; 3],
            depth,
            count,
            phase: phase + shift,
            sharp: 1.0,
        }]
    };
    let outer = radius + spread;
    let vasogenic = mask(&[WHITE, DEEP]);
    let brain_and_csf = mask(&INTRACRANIAL);
    for (state, over, cons) in [
        (
            OEDEMA,
            vasogenic,
            blob(outer, 0.5 * spread / outer, 7.0, 1.0),
        ),
        (RIM, brain_and_csf, blob(radius, 0.12, 5.0, 2.0)),
        (CORE, brain_and_csf, blob(0.62 * radius, 0.2, 4.0, 3.0)),
    ] {
        ctx.scene.push(Prim {
            tissue: None,
            state: Some(state),
            over,
            cons,
        });
    }
    let warp = Warp {
        centre,
        radius,
        amp: 0.15 * radius,
        width: (2.0 * radius).min(room - radius),
    };
    ctx.scene.warp = warp;
    ctx.course.agent |= ctx.spec.contrast_agent;

    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(diameter));
    put(ctx.record, "centre_mm", floats(&centre));
    put(ctx.record, "oedema_spread_mm", Rec::F(spread));
    put(ctx.record, "displacement_mm", Rec::F(warp.amp));
    put(
        ctx.record,
        "displacement_reach_mm",
        Rec::F(warp.radius + warp.width),
    );
    put(
        ctx.record,
        "contrast_agent",
        Rec::S(if ctx.spec.contrast_agent { "yes" } else { "no" }.into()),
    );
    Ok(())
}
