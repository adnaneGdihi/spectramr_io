//! Diseases of the kidneys: a cyst, a cancer, a dilated pelvis and polycystic kidneys.

use super::abdomen::Organs;
use super::kidney::{self, FOLLOWS, Kidney};
use super::tissues::*;
use super::{P, SIDES, grow, note, place};
use crate::core::error::{Error, Result};
use crate::patient::body::*;
use crate::patient::draw::{Rec, floats, put};
use crate::patient::shape::Con;
use crate::patient::tissue::{FAT, MUSCLE};
use crate::patient::{Anat, Ctx};

const KIDNEY: [u8; 2] = [RENAL_CORTEX, RENAL_MEDULLA];
/// What a lesion of a kidney may grow into.
const ABOUT: [u8; 4] = [RENAL_CORTEX, RENAL_MEDULLA, FAT, URINE];
/// A mass also takes the place of its neighbours, which give way to it in a body.
const GIVING: [u8; 9] = [
    RENAL_CORTEX,
    RENAL_MEDULLA,
    FAT,
    URINE,
    BLOOD,
    LIVER,
    SPLEEN,
    BOWEL,
    MUSCLE,
];

pub(super) fn organs<'a>(ctx: &Ctx<'a>, name: &str) -> Result<&'a Organs> {
    match ctx.anat {
        Anat::Abdomen(a) => a.organs.as_deref(),
        _ => None,
    }
    .ok_or_else(|| {
        Error::Runtime(format!(
            "patient_twin: {name} needs an abdomen of a true shape"
        ))
    })
}

fn side(ctx: &mut Ctx) -> usize {
    ctx.draws.below(2)
}

/// The centre of a ball that bulges out of the outer border of kidney `k`.
fn border(ctx: &mut Ctx, k: &Kidney, radius: f64, depth: f64) -> P {
    let up = ctx.draws.range(-0.62, 0.62);
    let angle = ctx.draws.range(-1.1, 1.1f64);
    let wide = (1.0f64 - up * up).sqrt();
    let [ax, ay, az] = k.axes;
    let out = 1.0 - depth * radius / ax;
    let [x, y] = [ax * wide * angle.cos(), ay * wide * angle.sin()];
    k.at([out * x, out * y, up * az])
}

/// One cyst that bulges out of its kidney.
pub fn cyst(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "renal_cyst")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 5.0 + 25.0 * severity;
    let i = side(ctx);
    let c = border(ctx, &o.kidneys[i], radius, 0.35);
    let ball = solid(c, [radius; 3]);
    grow(
        ctx.scene,
        URINE,
        RENAL_CYST,
        &GIVING,
        vec![o.build.cavity(), ball],
    );
    note(ctx.record, severity, radius, c);
    put(ctx.record, "side", Rec::S(SIDES[i].into()));
    Ok(())
}

/// A solid mass; above half of the largest size its middle is necrotic.
pub fn cancer(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "renal_cancer")?;
    let severity = ctx.severity(0.1, 1.0);
    let radius = 8.0 + 30.0 * severity;
    let i = side(ctx);
    let c = border(ctx, &o.kidneys[i], radius, 0.6);
    let phase = ctx.draws.range(0.0, std::f64::consts::TAU);
    let mass = Con::Folded {
        c,
        a: [radius, 0.95 * radius, radius],
        depth: 0.1,
        count: 5.0,
        phase,
        sharp: 1.0,
    };
    let within = vec![o.build.cavity(), mass];
    grow(ctx.scene, RENAL_CORTEX, RENAL_CANCER, &GIVING, within);
    let core = if severity > 0.5 { 0.5 * radius } else { 0.0 };
    if core > 0.0 {
        let c = [c[0], c[1] - 0.1 * radius, c[2]];
        let dead = solid(c, [core, 0.8 * core, core]);
        mark(ctx.scene, RENAL_NECROSIS, &[RENAL_CORTEX], vec![mass, dead]);
    }
    note(ctx.record, severity, radius, c);
    put(ctx.record, "side", Rec::S(SIDES[i].into()));
    put(ctx.record, "necrosis_mm", Rec::F(2.0 * core));
    Ok(())
}

/// The pelvis, the calyces and the ureter of one kidney filled up behind an obstruction, over a thinner cortex.
pub fn hydronephrosis(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "hydronephrosis")?;
    let severity = ctx.severity(0.1, 1.0);
    let i = side(ctx);
    let k = &o.kidneys[i];
    let wide = 1.6 + 2.0 * severity;
    let over = [RENAL_CORTEX, RENAL_MEDULLA, FAT, URINE, BLOOD];
    for part in kidney::drain(k, o.build.size, wide) {
        grow(ctx.scene, URINE, HYDRONEPHROSIS, &over, vec![part]);
    }
    let [ax, ay, az] = k.axes;
    let grown = 0.55 + 0.45 * severity;
    let pelvis = [0.42 * ax, 0.45 * ay, 0.42 * az].map(|v| v * grown);
    let own = k.own([-0.35 * ax, 0.0, 0.0]);
    grow(
        ctx.scene,
        URINE,
        HYDRONEPHROSIS,
        &over,
        vec![k.pose.solid(own, pelvis)],
    );
    // The calyces are clubs that reach into the pyramids.
    for h in [-0.6, -0.3, 0.0, 0.3, 0.6] {
        let from = k.at([-0.2 * ax, 0.0, 0.55 * h * az]);
        let to = k.at([(0.12 + 0.3 * grown) * ax * (1.0 - 0.6 * h * h), 0.0, h * az]);
        let club = super::rod(from, to, [2.0 + 2.5 * severity, 3.0 + 6.0 * severity]);
        grow(ctx.scene, URINE, HYDRONEPHROSIS, &over, vec![club]);
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "side", Rec::S(SIDES[i].into()));
    put(ctx.record, "ureter_mm", Rec::F(2.0 * 2.0 * wide));
    put(
        ctx.record,
        "centre_mm",
        floats(&k.at([-0.35 * ax, 0.0, 0.0])),
    );
    Ok(())
}

/// Cysts in each kidney at a severity of 1.
const CYSTS: usize = 34;

/// Two large kidneys full of cysts; `change` has made them larger.
pub fn polycystic(ctx: &mut Ctx) -> Result<()> {
    let o = organs(ctx, "polycystic_kidneys")?;
    let severity = ctx.severity(0.2, 1.0);
    let mut sizes = Vec::new();
    for k in &o.rest_kidneys {
        let mut taken: Vec<(P, f64)> = Vec::new();
        let count = (CYSTS as f64 * (0.35 + 0.65 * severity)) as usize;
        for n in 0..count {
            // Large ones first, so that the small ones fill what is left.
            let share = 1.0 - n as f64 / CYSTS as f64;
            let radius = (3.0 + 15.0 * share * share) * (0.6 + 0.4 * severity);
            let reach = k.axes[2];
            let boxed = [0.85 * reach, 0.6 * reach, reach];
            let found = place(
                &mut ctx.draws,
                &o.rest,
                &KIDNEY,
                (k.pose.c, boxed),
                (radius, 0.6),
                &taken,
            );
            taken.extend(found.map(|p| (p, radius)));
        }
        for &(p, radius) in &taken {
            let ball = solid(o.breath.carry(p, FOLLOWS), [radius; 3]);
            grow(
                ctx.scene,
                URINE,
                RENAL_CYST,
                &ABOUT,
                vec![o.build.cavity(), ball],
            );
        }
        sizes.push(taken.len());
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "cysts_right", Rec::I(sizes[0] as i64));
    put(ctx.record, "cysts_left", Rec::I(sizes[1] as i64));
    Ok(())
}
