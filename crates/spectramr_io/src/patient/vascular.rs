//! Bleeding with its oedema and mass effect, and the white-matter disease of age: their lesion states and how
//! `PatientSpec` draws them. The states follow those of `super::organs` and draw after them, so an earlier
//! patient keeps its values. Sizes and places are assumptions.

use super::draw::{Rec, floats, put};
use super::organs::N_ORGAN_STATE;
use super::shape::{Con, Prim, Warp, mask};
use super::states::{N_FIRST_STATE, State};
use super::structure::N_STRUCTURE_STATE;
use super::tissue::*;
use super::{Anat, Ctx, refuse};
use crate::core::error::{Error, Result};
use std::f64::consts::TAU;

use super::body::N_BODY_STATE;

const STATE: u8 = (N_FIRST_STATE + N_BODY_STATE + N_STRUCTURE_STATE + N_ORGAN_STATE) as u8;
const HAEMOSIDERIN: u8 = STATE + 5;
const WHITE_DISEASE: u8 = STATE + 6;
pub(super) const N_VASCULAR_STATE: usize = 7;
/// The label of the first of them.
const LABEL: u8 = 62;

const fn state(name: &'static str, label: u8, v: [f64; 4]) -> State {
    State {
        name,
        label: LABEL + label,
        host: Some(WHITE),
        t1: [a(v[0]); 2],
        t2: [a(v[1]); 2],
        pd: a(v[2]),
        adc: a(v[3]),
    }
}

/// T1, T2, PD and ADC over white matter. The blood has the values of `blood_products.MAGNETIC`, which a test compares.
pub(super) const VASCULAR_STATES: [State; N_VASCULAR_STATE] = [
    state("haemorrhage_hyperacute", 0, [1.3, 1.5, 1.15, 0.8]),
    state("haemorrhage_acute", 1, [1.3, 0.6, 1.0, 0.7]),
    state("haemorrhage_early_subacute", 2, [0.45, 0.55, 1.0, 0.7]),
    state("haemorrhage_late_subacute", 3, [0.45, 2.0, 1.2, 1.5]),
    state("haemorrhage_chronic", 4, [3.0, 5.0, 1.3, 3.0]),
    state("haemosiderin", 5, [1.1, 0.5, 0.9, 1.0]),
    state("white_matter_disease", 6, [1.35, 1.35, 1.1, 1.4]),
];

/// The stages of a haemorrhage, in the order of its states.
pub const STAGES: [&str; 5] = [
    "hyperacute",
    "acute",
    "early_subacute",
    "late_subacute",
    "chronic",
];
/// The lesion state of the blood of a stage.
pub(super) fn bleeding(stage: usize) -> u8 {
    STATE + stage as u8
}
/// Volume of the oedema over that of the blood by stage, on the curve of `haemorrhage.OEDEMA` at 0.25, 2, 5, 10 and
/// 60 days.
const SWOLLEN: [f64; 5] = [0.3, 1.3, 1.6, 2.1, 0.0];
/// Radius of the largest haematoma, room beside it, thickness of a haemosiderin rim, mm.
const LARGEST: f64 = 22.0;
const MARGIN: f64 = 6.0;
const RIM_MM: f64 = 2.0;
/// The tissue at the edge of fresh blood lay at half its radius, so 7/8 of its volume is pushed aside.
const PUSHED: f64 = 0.5;

pub fn haemorrhage(ctx: &mut Ctx) -> Result<()> {
    let Anat::Brain(brain) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: haemorrhage needs a brain".into(),
        ));
    };
    if ctx.scene.warp != Warp::default() {
        return refuse(
            "a tumour and a haemorrhage both push tissue aside, and one patient has one mass effect; \
             give the bleeding of a tumour to course(bleeding=)"
                .into(),
        );
    }
    let severity = ctx.severity(0.1, 0.9);
    let drawn = ctx.draws.below(STAGES.len());
    let stage = match &ctx.spec.stage {
        Some(name) => STAGES.iter().position(|s| s == name).unwrap_or(drawn),
        None => drawn,
    };
    let side = ctx.draws.side();
    let phase = ctx.draws.range(0.0, TAU);
    let skull = brain.inner_skull;
    let narrow = skull[0].min(skull[1]);
    let need = (LARGEST + MARGIN).min(0.5 * narrow);
    let radius = 8.0 + (LARGEST - 8.0) * severity;
    let mut found = None;
    for _ in 0..2000 {
        let c = [
            side * ctx.draws.range(14.0, 40.0),
            ctx.draws.range(-45.0, 35.0),
            0.0,
        ];
        let q = (c[0] / skull[0]).hypot(c[1] / skull[1]);
        let room = (1.0 - q) * narrow;
        let tissue = ctx.scene.eval(c).0;
        if room >= need && (tissue == WHITE || tissue == DEEP) {
            found = Some((c, room));
            break;
        }
    }
    let Some((centre, room)) = found.filter(|f| f.1 > radius) else {
        return Err(Error::Runtime(format!(
            "patient_twin: no room for a haemorrhage of {radius:.0} mm radius"
        )));
    };
    let blob = |r: f64, depth: f64, shift: f64| {
        vec![Con::Folded {
            c: centre,
            a: [r; 3],
            depth,
            count: 5.0,
            phase: phase + shift,
            sharp: 1.0,
        }]
    };
    let outer = radius * (1.0 + SWOLLEN[stage]).cbrt();
    let inside = mask(&super::brain::INTRACRANIAL);
    let mut paint = |state: u8, over: u64, cons: Vec<Con>| {
        ctx.scene.push(Prim {
            tissue: None,
            state: Some(state),
            over,
            cons,
        });
    };
    if outer > radius {
        paint(OEDEMA, mask(&[WHITE, DEEP]), blob(outer, 0.15, 0.0));
    }
    let chronic = stage == STAGES.len() - 1;
    if chronic {
        paint(HAEMOSIDERIN, inside, blob(radius, 0.12, 0.0));
        paint(
            STATE + stage as u8,
            inside,
            blob(radius - RIM_MM, 0.12, 0.0),
        );
    } else {
        paint(STATE + stage as u8, inside, blob(radius, 0.12, 0.0));
        ctx.scene.warp = Warp {
            centre,
            radius,
            amp: PUSHED * radius,
            width: (2.0 * radius).min(room - radius),
        };
    }
    let warp = ctx.scene.warp;
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "stage", Rec::S(STAGES[stage].into()));
    put(ctx.record, "radius_mm", Rec::F(radius));
    put(ctx.record, "oedema_radius_mm", Rec::F(outer));
    put(ctx.record, "centre_mm", floats(&centre));
    put(ctx.record, "displacement_mm", Rec::F(warp.amp));
    Ok(())
}

/// Foci in the deep white matter at a severity of 1.
const FOCI: usize = 24;

/// Caps and bands along the lateral ventricles, and foci in the deep white matter. The places do not depend on the
/// severity, so that a mild patient has a part of what the same patient has later.
pub fn white_matter(ctx: &mut Ctx) -> Result<()> {
    let Anat::Brain(brain) = ctx.anat else {
        return Err(Error::Runtime(
            "patient_twin: white_matter_disease needs a brain".into(),
        ));
    };
    let severity = ctx.severity(0.2, 1.0);
    let band = 0.5 + 6.5 * severity;
    let host = mask(&[WHITE]);
    let mut paint = |c: [f64; 3], a: [f64; 3], rot: f64| {
        ctx.scene.push(Prim {
            tissue: None,
            state: Some(WHITE_DISEASE),
            over: host,
            cons: vec![Con::In { c, a, rot }],
        });
    };
    // The third ventricle, the last, has no white matter around it.
    for v in brain.ventricles.iter().take(4) {
        paint(v.c, v.a.map(|r| r + band), v.rot);
    }
    let shown = (FOCI as f64 * severity * severity).round() as usize;
    let [px, py, _] = brain.pial;
    for i in 0..FOCI {
        let u = std::array::from_fn::<f64, 5, _>(|_| ctx.draws.unit());
        let (angle, far) = (TAU * u[0], 0.45 + 0.35 * u[1]);
        let c = [
            px * far * angle.cos(),
            0.85 * py * far * angle.sin(),
            -10.0 + 40.0 * u[2],
        ];
        let r = (1.0 + 2.5 * u[3]) * (0.5 + 0.5 * severity);
        if i < shown {
            paint(c, [r, r * (0.6 + 0.4 * u[4]), r], angle);
        }
    }
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "band_mm", Rec::F(band));
    put(ctx.record, "foci", Rec::I(shown as i64));
    Ok(())
}
