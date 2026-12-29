//! Diseases of one hip: dead bone under the surface of the head, a worn joint and a torn labrum. Sizes and
//! places are assumptions. A worn joint keeps its width: fluid lies where cartilage is lost.

use super::body::{mark, solid};
use super::draw::{Rec, floats, put};
use super::extra_axial::sided;
use super::hip::{Hip, OPEN, RIM_AT, ball, beyond};
use super::late::*;
use super::organs::VERTEBRAL;
use super::shape::{Con, turn};
use super::structure::LIGAMENT;
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};

fn hip<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Hip> {
    match ctx.anat {
        Anat::Hip(h) => Ok(h),
        _ => Err(Error::Runtime(format!("patient_twin: {name} needs a hip"))),
    }
}

/// The top of a head, where it carries the weight, `mm` from its centre and a little to the front.
fn top(c: [f64; 3], mm: f64) -> [f64; 3] {
    [c[0], c[1] - 0.97 * mm, c[2] + 0.24 * mm]
}

/// Bone that has lost its blood, in a dark line against the living one, with oedema down to the neck when severe.
pub(super) fn necrosis(ctx: &mut Ctx) -> Result<()> {
    let h = hip(ctx, "avascular_necrosis")?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let c = h.centre(side);
    let wide = 9.0 + 13.0 * severity;
    let centre = top(c, h.radius);
    let zone = |d: f64| solid(centre, [wide + d, 0.62 * wide + d, 0.9 * wide + d]);
    let bony = [MARROW, VERTEBRAL];
    if severity > 0.5 {
        let around = Con::Rod {
            from: c,
            to: [side * h.base[0], h.base[1], h.base[2]],
            radii: [h.radius, 0.7 * h.radius],
        };
        mark(ctx.scene, BONE_OEDEMA, &bony, vec![around]);
    }
    mark(
        ctx.scene,
        NECROSIS_RIM,
        &bony,
        vec![zone(1.6), ball(c, h.radius)],
    );
    mark(
        ctx.scene,
        NECROSIS,
        &bony,
        vec![zone(0.0), ball(c, h.radius)],
    );
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "side", Rec::S(sided(side)));
    put(ctx.record, "centre_mm", floats(&centre));
    put(ctx.record, "width_mm", Rec::F(2.0 * wide));
    Ok(())
}

/// Thin cartilage at the top, spurs round the head, cysts on both sides of the joint and fluid round the neck.
pub(super) fn arthritis(ctx: &mut Ctx) -> Result<()> {
    let h = hip(ctx, "osteoarthritis")?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let c = h.centre(side);
    let [surface, cup, bone] = h.layers;
    let r = h.radius;
    let lost = 0.2 + 0.8 * severity;
    let wear = r * (0.5 + 0.5 * severity);
    let worn = ball(top(c, r), wear);
    mark(
        ctx.scene,
        WORN,
        &[CARTILAGE],
        vec![ball(top(c, r), 1.3 * wear)],
    );
    let gone = vec![
        worn,
        beyond(c, surface - lost * (surface - r)),
        ball(c, cup + lost * (bone - cup)),
    ];
    mark(ctx.scene, WORN_OFF, &[CARTILAGE], gone);
    // Swollen capsule around the neck.
    let swell = 2.0 + 6.0 * severity;
    let neck = Con::Rod {
        from: c,
        to: [side * h.base[0], h.base[1], h.base[2]],
        radii: [0.82 * r + swell, 0.6 * r + 0.3 * swell],
    };
    let out = h.cup(side, RIM_AT * r + 2.0, false);
    mark(
        ctx.scene,
        EFFUSION,
        &[FAT, FLUID, LIGAMENT, MUSCLE],
        vec![neck, out],
    );
    let spur = 1.5 + 4.5 * severity;
    let collar = vec![
        ball(c, surface + spur),
        beyond(c, r - 0.5),
        h.cup(side, 0.45 * r + 1.0 + spur, true),
        h.cup(side, 0.45 * r + 1.0, false),
    ];
    mark(
        ctx.scene,
        OSTEOPHYTE,
        &[FAT, FLUID, LIGAMENT, MUSCLE],
        collar,
    );
    let count = 1 + (3.0 * severity).round() as usize;
    for i in 0..count {
        let size = (1.6 + 3.2 * severity) * ctx.draws.range(0.7, 1.0);
        let x = ctx.draws.range(-0.35, 0.35) * r;
        // In the cup and in the head in turn.
        let away = if i % 2 == 0 {
            bone + 2.6 + size
        } else {
            r - 2.0 - size
        };
        let mut at = top(c, away);
        at[0] += x;
        at[1] += if i % 2 == 0 { 0.0 } else { 0.2 * x.abs() };
        at[2] = if i == 0 { 0.0 } else { at[2] };
        mark(
            ctx.scene,
            CYST,
            &[MARROW, VERTEBRAL, BONE],
            vec![ball(at, size)],
        );
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "side", Rec::S(sided(side)));
    put(ctx.record, "centre_mm", floats(&top(c, r)));
    put(ctx.record, "cartilage_lost", Rec::F(lost));
    put(ctx.record, "cysts", Rec::I(count as i64));
    put(ctx.record, "osteophyte_mm", Rec::F(spur));
    Ok(())
}

/// Fluid in a cleft between the upper labrum and the rim of the cup.
pub(super) fn tear(ctx: &mut Ctx) -> Result<()> {
    let h = hip(ctx, "labral_tear")?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let c = h.centre(side);
    // Up and out at a right angle to the way the cup opens.
    let away = [side * OPEN[1], -OPEN[0]];
    let len = away[0].hypot(away[1]);
    let r = h.layers[2] + 0.4;
    let deep = RIM_AT * h.radius + 2.4;
    let centre = [
        c[0] + r * away[0] / len + deep * side * OPEN[0],
        c[1] + r * away[1] / len + deep * OPEN[1],
        c[2],
    ];
    let cleft = Con::Turned {
        c: centre,
        a: [0.7 + 0.9 * severity, 5.0, 4.0 + 10.0 * severity],
        q: turn([0.0, 0.0, 1.0], side * ctx.draws.range(0.5, 1.0)),
        within: true,
    };
    mark(ctx.scene, LABRAL_TEAR, &[MENISCUS], vec![cleft]);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "side", Rec::S(sided(side)));
    put(ctx.record, "centre_mm", floats(&centre));
    put(ctx.record, "length_mm", Rec::F(8.0 + 20.0 * severity));
    Ok(())
}
