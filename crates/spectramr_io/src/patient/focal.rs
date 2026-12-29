//! Lesions inside a brain: an abscess with its rim and oedema, metastases at the border of the grey matter, a
//! cavernoma in a ring of iron, and the sclerosis of one hippocampus. Sizes and places are assumptions.

use super::before::severity;
use super::brain::{Brain, INTRACRANIAL};
use super::draw::{Rec, floats, put};
use super::extra_axial::{brain, mark, push_aside, sided, yes};
use super::late::{ABSCESS_CORE, ABSCESS_RIM, CAVERNOMA, CAVERNOMA_RIM, METASTASIS, SCLEROSIS};
use super::shape::{Con, Scene, Warp};
use super::tissue::*;
use super::{Ctx, refuse};
use crate::core::error::{Error, Result};
use std::f64::consts::{PI, TAU};

/// Where a lesion lies and how far the inner skull is at least.
struct Site {
    centre: [f64; 3],
    room: f64,
}

/// A place in the white or the deep grey matter of the reference slice with `need` mm to the skull.
fn within(ctx: &mut Ctx, b: &Brain, need: f64, name: &str) -> Result<Site> {
    let skull = b.inner_skull;
    let narrow = skull[0].min(skull[1]);
    let side = ctx.draws.side();
    for _ in 0..2000 {
        let centre = [
            side * ctx.draws.range(14.0, 42.0),
            ctx.draws.range(-48.0, 40.0),
            0.0,
        ];
        let q = (centre[0] / skull[0]).hypot(centre[1] / skull[1]);
        let room = (1.0 - q) * narrow;
        let tissue = ctx.scene.eval(centre).0;
        if room >= need.min(0.5 * narrow) && (tissue == WHITE || tissue == DEEP) {
            return Ok(Site { centre, room });
        }
    }
    Err(Error::Runtime(format!("patient_twin: no room for {name}")))
}

fn blob(c: [f64; 3], r: f64, (depth, count, phase): (f64, f64, f64)) -> Vec<Con> {
    vec![Con::Folded {
        c,
        a: [r; 3],
        depth,
        count,
        phase,
        sharp: 1.0,
    }]
}

/// Pus in a thin smooth capsule with oedema around.
pub(super) fn abscess(ctx: &mut Ctx) -> Result<()> {
    const LARGEST: f64 = 18.0;
    const WALL: f64 = 2.2;
    let b = brain(ctx, "abscess")?;
    let severity = ctx.severity(0.1, 0.9);
    let radius = 7.0 + (LARGEST - 7.0) * severity;
    let Site { centre, room } = within(ctx, b, LARGEST + 6.0, "an abscess")?;
    if room <= radius {
        return refuse(format!("no room for an abscess of {radius:.0} mm radius"));
    }
    let spread = radius * ctx.draws.range(0.5, 0.9);
    let phase = ctx.draws.range(0.0, TAU);
    mark(
        ctx,
        OEDEMA,
        &[WHITE, DEEP],
        blob(centre, radius + spread, (0.2, 6.0, phase)),
    );
    mark(
        ctx,
        ABSCESS_RIM,
        &INTRACRANIAL,
        blob(centre, radius, (0.06, 4.0, phase)),
    );
    let core = blob(centre, radius - WALL, (0.06, 4.0, phase));
    mark(ctx, ABSCESS_CORE, &INTRACRANIAL, core);
    ctx.course.agent |= ctx.spec.contrast_agent;
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "wall_mm", Rec::F(WALL));
    put(ctx.record, "centre_mm", floats(&centre));
    put(ctx.record, "oedema_spread_mm", Rec::F(spread));
    put(
        ctx.record,
        "contrast_agent",
        Rec::S(yes(ctx.spec.contrast_agent)),
    );
    let warp = Warp {
        centre,
        radius,
        amp: 0.3 * radius,
        width: (2.0 * radius).min(room - radius),
    };
    push_aside(ctx, "abscess", warp)
}

/// How many metastases a severity of 1 gives.
const MOST: usize = 10;
/// None lies in the walls of the fissure between the hemispheres, mm.
const MIDLINE: f64 = 12.0;

/// The outermost white matter under cortex, of the slice at `z` in the direction `angle`.
fn border(scene: &Scene, b: &Brain, angle: f64, z: f64) -> Option<[f64; 3]> {
    let [px, py, _] = b.pial;
    let on = |i: i32| {
        let r = 1.0 - 0.006 * f64::from(i);
        [r * px * angle.cos(), r * py * angle.sin(), z]
    };
    let is = |i: i32, tissue: u8| scene.eval(on(i)).0 == tissue;
    (1..100)
        .find(|&i| is(i, WHITE) && is(i - 1, CORTEX))
        .map(on)
        .filter(|p| p[0].abs() > MIDLINE)
}

/// Balls at the border of the grey and the white matter, the larger ones in oedema. The first lies on the
/// reference slice, and a milder patient has the first of those that the same seed has when severe.
pub(super) fn metastases(ctx: &mut Ctx) -> Result<()> {
    let b = brain(ctx, "metastases")?;
    let severity = ctx.severity(0.1, 1.0);
    let shown = 2 + ((MOST - 2) as f64 * severity).round() as usize;
    let mut found: Vec<([f64; 3], f64)> = Vec::new();
    for i in 0..MOST {
        let most = 3.0 + 7.0 * ctx.draws.unit() * ctx.draws.unit();
        for _ in 0..400 {
            let angle = ctx.draws.range(0.0, TAU);
            let up = ctx.draws.range(-15.0, 38.0);
            let z = if i == 0 { 0.0 } else { up };
            let clear = |p: &[f64; 3]| {
                found.iter().all(|(c, r)| {
                    let gap: f64 = (0..3).map(|k| (c[k] - p[k]).powi(2)).sum();
                    gap.sqrt() > r + most + 4.0
                })
            };
            if let Some(p) = border(ctx.scene, b, angle, z).filter(clear) {
                found.push((p, most));
                break;
            }
        }
    }
    let list: Vec<_> = found
        .iter()
        .take(shown)
        .map(|&(c, most)| (c, most * (0.5 + 0.5 * severity)))
        .collect();
    for &(c, r) in list.iter().filter(|(_, r)| *r > 3.5) {
        mark(ctx, OEDEMA, &[WHITE], blob(c, 1.9 * r, (0.25, 5.0, c[0])));
    }
    let mut volume = 0.0;
    let mut rows = Vec::new();
    for &(c, r) in &list {
        mark(
            ctx,
            METASTASIS,
            &[WHITE, CORTEX, DEEP],
            blob(c, r, (0.05, 3.0, c[1])),
        );
        volume += 4.0 / 3.0 * PI * r.powi(3);
        let mut row = Vec::new();
        put(&mut row, "centre_mm", floats(&c));
        put(&mut row, "diameter_mm", Rec::F(2.0 * r));
        rows.push(Rec::M(row));
    }
    ctx.course.agent |= ctx.spec.contrast_agent;
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "lesion_count", Rec::I(list.len() as i64));
    put(ctx.record, "lesion_volume_mm3", Rec::F(volume));
    put(ctx.record, "lesions", Rec::L(rows));
    put(
        ctx.record,
        "contrast_agent",
        Rec::S(yes(ctx.spec.contrast_agent)),
    );
    Ok(())
}

/// Lobes of old and new blood in a dark ring; it pushes nothing aside.
pub(super) fn cavernoma(ctx: &mut Ctx) -> Result<()> {
    const RING: f64 = 1.4;
    let b = brain(ctx, "cavernoma")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 4.0 + 7.0 * severity;
    let Site { centre, .. } = within(ctx, b, 14.0, "a cavernoma")?;
    let lobes = (0.2, 6.0, ctx.draws.range(0.0, TAU));
    let host = [WHITE, DEEP, CORTEX];
    mark(ctx, CAVERNOMA_RIM, &host, blob(centre, radius, lobes));
    mark(ctx, CAVERNOMA, &host, blob(centre, radius - RING, lobes));
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&centre));
    Ok(())
}

/// One hippocampus, already drawn small, with a long T2.
pub(super) fn sclerosis(ctx: &mut Ctx) -> Result<()> {
    let b = brain(ctx, "epilepsy_sclerosis")?;
    let severity = severity(ctx.spec, &mut ctx.draws);
    let side = ctx.draws.side();
    let Some(both) = b.hippocampi else {
        return refuse("epilepsy_sclerosis needs the detail 'hippocampus'".into());
    };
    let body = both[usize::from(side > 0.0)];
    mark(ctx, SCLEROSIS, &[DEEP], vec![body.inside()]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "side", Rec::S(sided(side)));
    put(ctx.record, "centre_mm", floats(&body.c));
    Ok(())
}
