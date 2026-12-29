//! Diseases of the lungs, the arteries of the lungs and the sac of the heart, as lesion states of a `super::thorax`.
//! The states follow every earlier one and draw after them, so an earlier patient keeps its values. Values, sizes and
//! places are assumptions; `severity` sets how far a disease goes, not its values.

use super::body::*;
use super::draw::{Rec, floats, put};
use super::rows::Pathology;
use super::shape::{Con, Prim, mask};
use super::states::{HEALTHY, N_BEFORE_CHEST, State};
use super::thorax::{FLOOR, Thorax, lung};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};
use std::f64::consts::{PI, TAU};

const STATE: u8 = N_BEFORE_CHEST as u8;
const NODULE: u8 = STATE;
const EFFUSION: u8 = STATE + 1;
const CONSOLIDATION: u8 = STATE + 2;
const EMPHYSEMA: u8 = STATE + 3;
const FIBROSIS: u8 = STATE + 4;
const EMBOLUS: u8 = STATE + 5;
const PERICARDIAL: u8 = STATE + 6;
pub(super) const N_CHEST_STATE: usize = 7;
/// The label of the first of them.
const LABEL: u8 = N_LABEL_BEFORE_CHEST as u8;

const fn state(name: &'static str, label: u8, host: Option<u8>, v: [f64; 4]) -> State {
    State {
        name,
        label: LABEL + label,
        host,
        t1: [a(v[0]); 2],
        t2: [a(v[1]); 2],
        pd: a(v[2]),
        adc: a(v[3]),
    }
}

/// T1, T2, PD and ADC over the host: solid tissue takes the values of muscle, fluid those of fluid.
pub(super) const CHEST_STATES: [State; N_CHEST_STATE] = [
    state("lung_nodule", 0, Some(MUSCLE), [1.15, 2.6, 0.9, 0.9]),
    state("pleural_effusion", 1, Some(FLUID), [1.1, 0.6, 1.0, 1.1]),
    state("lung_consolidation", 2, Some(MUSCLE), [1.2, 2.9, 0.85, 1.3]),
    state("lung_emphysema", 3, Some(LUNG), [0.9, 0.9, 0.5, 1.2]),
    state("lung_fibrosis", 4, Some(LUNG), [0.95, 1.2, 2.2, 0.8]),
    state("pulmonary_embolus", 5, Some(BLOOD), [0.55, 0.25, 0.9, 0.5]),
    state("pericardial_effusion", 6, Some(FLUID), [1.1, 0.6, 1.0, 1.1]),
];

type Apply = fn(&mut Ctx) -> Result<()>;

const fn row(name: &'static str, max_pixel_mm: f64, whole_organ: bool, apply: Apply) -> Pathology {
    Pathology {
        name,
        anatomy: "thorax",
        stages: &[],
        max_pixel_mm,
        whole_organ,
        apply,
    }
}

const ANY_PIXEL: f64 = f64::INFINITY;
pub(super) const ROWS: [Pathology; N_CHEST_STATE] = [
    row("lung_nodule", 3.5, false, nodule),
    row("pleural_effusion", ANY_PIXEL, false, effusion),
    row("pneumonia", ANY_PIXEL, false, pneumonia),
    row("emphysema", ANY_PIXEL, true, emphysema),
    row("lung_fibrosis", ANY_PIXEL, true, fibrosis),
    row("pulmonary_embolism", 3.5, false, embolism),
    row("pericardial_effusion", 3.5, false, pericardial),
];

fn chest<'a>(ctx: &Ctx<'a>) -> Result<&'a Thorax> {
    match ctx.anat {
        Anat::Thorax(t) => Ok(t),
        _ => Err(Error::Runtime(
            "patient_twin: a disease of the chest needs a thorax".into(),
        )),
    }
}

fn paint(ctx: &mut Ctx, state: u8, over: &[u8], cons: Vec<Con>) {
    ctx.scene.push(Prim {
        tissue: None,
        state: Some(state),
        over: mask(over),
        cons,
    });
}

fn say_side(ctx: &mut Ctx, side: f64) {
    let name = if side > 0.0 { "left" } else { "right" };
    put(ctx.record, "side", Rec::S(name.into()));
}

/// A ball of 6 to 60 mm in the middle of one lung; above 30 mm it is called a mass.
fn nodule(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    let (out, y, up) = (
        ctx.draws.unit(),
        ctx.draws.range(-14.0, 34.0),
        ctx.draws.range(-0.4, 0.4),
    );
    let radius = 3.0 + 27.0 * severity;
    // From the hilum outwards, clear of the ribs.
    let near = 88.0 + 6.0 * (out - 0.5) * (30.0 - radius).max(0.0) / 5.0;
    let c = t.wall.at(side * near, y, up * radius);
    let ball = Con::Folded {
        c,
        a: [radius; 3],
        depth: 0.12,
        count: 9.0,
        phase: TAU * out,
        sharp: 2.0,
    };
    let mut cons = lung(&t.wall, side);
    cons.push(ball);
    paint(ctx, NODULE, &[LUNG, BLOOD], cons);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "diameter_mm", Rec::F(2.0 * radius));
    put(ctx.record, "centre_mm", floats(&c));
    say_side(ctx, side);
    let kind = if radius > 15.0 { "mass" } else { "nodule" };
    put(ctx.record, "kind", Rec::S(kind.into()));
    Ok(())
}

/// Fluid between lung and wall. The patient lies on the back, so it stands behind a level surface.
fn effusion(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.1, 1.0);
    let side = ctx.draws.side();
    // The back of the lung lies some 86 mm behind the middle of the chest.
    let level = (80.0 - 62.0 * severity) * t.wall.size;
    let mut cons = lung(&t.wall, side);
    cons.push(Con::Half {
        nx: 0.0,
        ny: -1.0,
        d: -level,
    });
    paint(ctx, EFFUSION, &[LUNG, BLOOD], cons);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "level_y_mm", Rec::F(level));
    say_side(ctx, side);
    Ok(())
}

/// A lobe, or part of it, full of fluid and cells; the airways and vessels in it stay.
fn pneumonia(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.2, 1.0);
    let side = ctx.draws.side();
    let phase = ctx.draws.range(0.0, TAU);
    let c = t.wall.at(side * 88.0, 44.0, -28.0);
    let k = 0.45 + 0.55 * severity;
    let axes = [52.0 * k, 46.0 * k, 78.0 * k];
    let mut cons = lung(&t.wall, side);
    cons.push(Con::Folded {
        c,
        a: axes,
        depth: 0.18,
        count: 7.0,
        phase,
        sharp: 1.0,
    });
    paint(ctx, CONSOLIDATION, &[LUNG], cons);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "centre_mm", floats(&c));
    put(ctx.record, "lobe", Rec::S("lower".into()));
    say_side(ctx, side);
    Ok(())
}

/// Lung that has lost half of its tissue, in both upper lobes and from there downwards.
fn emphysema(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.2, 1.0);
    let k = 0.55 + 0.75 * severity;
    for side in [-1.0, 1.0] {
        let c = t.wall.at(side * 78.0, -8.0, 62.0);
        let mut cons = lung(&t.wall, side);
        cons.push(solid(c, [58.0 * k, 72.0 * k, 122.0 * k]));
        paint(ctx, EMPHYSEMA, &[LUNG], cons);
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "lobes", Rec::S("upper, both sides".into()));
    Ok(())
}

/// Scars under the pleura of both lungs, thicker at the base and the back.
fn fibrosis(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.2, 1.0);
    let rind = 5.0 + 24.0 * severity;
    let top = 20.0 + 70.0 * severity;
    for side in [-1.0, 1.0] {
        let mut cons = lung(&t.wall, side);
        cons.push(super::chest_wall::below(top));
        paint(ctx, FIBROSIS, &[LUNG], cons);
        // What is left healthy: the core of the lung, further forward than its middle.
        let c = t.wall.at(side * 62.0, -18.0, 40.0);
        let core = solid(c, [100.0, 104.0 - rind, 164.0 - rind]);
        paint(ctx, HEALTHY, &[LUNG], vec![t.wall.cage(-1.5 - rind), core]);
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "rind_mm", Rec::F(rind));
    Ok(())
}

/// A clot in the artery of one lung, from its beginning into the lower lobe.
fn embolism(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.2, 1.0);
    let side = ctx.draws.side();
    // Rows: the trunk, the right and the left artery.
    let artery = &t.vessels.pulmonary[if side < 0.0 { 1 } else { 2 }];
    let filled = (0.25 + 0.65 * severity).sqrt();
    // The points from which a severe clot begins nearer to the trunk.
    let first = if severity > 0.6 { 1 } else { 2 };
    let rods: Vec<Con> = artery[first..]
        .windows(2)
        .map(|p| Con::Rod {
            from: [p[0][0], p[0][1], p[0][2]],
            to: [p[1][0], p[1][1], p[1][2]],
            radii: [p[0][3] * filled, p[1][3] * filled],
        })
        .collect();
    for rod in rods {
        paint(ctx, EMBOLUS, &[BLOOD], vec![rod]);
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "filled_share", Rec::F(filled * filled));
    say_side(ctx, side);
    Ok(())
}

/// Fluid in the sac around the heart, in the place of its fat and pushing the lung away.
fn pericardial(ctx: &mut Ctx) -> Result<()> {
    let t = chest(ctx)?;
    let severity = ctx.severity(0.1, 1.0);
    let h = &t.heart;
    let grown = -8.0 + 20.0 * severity;
    let a = h.axes.map(|v| v + grown);
    let sac = Con::Turned {
        c: h.centre,
        a,
        q: h.turn,
        within: true,
    };
    let cons = vec![t.wall.cage(-1.5), sac, super::chest_wall::above(FLOOR)];
    paint(ctx, PERICARDIAL, &[FAT, LUNG], cons);
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "sac_axes_mm", floats(&a));
    put(
        ctx.record,
        "sac_ml",
        Rec::F(4e-3 / 3.0 * PI * a.iter().product::<f64>()),
    );
    Ok(())
}
