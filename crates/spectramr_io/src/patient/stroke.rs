//! Ischaemic stroke: a lesion confined to one arterial territory on one side, with a stage that
//! sets the tissue values. The territories are simplified sectors (half-planes and tissues), not
//! an atlas. A chronic lesion shows no tissue loss.

use super::draw::{Rec, floats, put};
use super::shape::{Con, Prim, mask};
use super::tissue::*;
use super::{Anat, Ctx};
use crate::core::error::{Error, Result};

pub const STAGES: [&str; 3] = ["acute", "subacute", "chronic"];

struct Territory {
    name: &'static str,
    tissues: &'static [u8],
    /// Lesion centre as fractions of the pial semi-axes, on the positive side.
    centre: (f64, f64),
    /// `(sx, sy, d)` of `sx x/a + sy y/b <= d`, `x` mirrored to the positive side.
    sides: &'static [(f64, f64, f64)],
}

const CEREBRUM: &[u8] = &[CORTEX, DEEP, WHITE];

const TERRITORIES: [Territory; 4] = [
    Territory {
        name: "ACA",
        tissues: CEREBRUM,
        centre: (0.12, -0.52),
        sides: &[(1.0, 0.0, 0.24), (0.0, 1.0, 0.30)],
    },
    Territory {
        name: "MCA",
        tissues: CEREBRUM,
        centre: (0.62, -0.08),
        sides: &[(-1.0, 0.0, -0.24), (0.0, 1.0, 0.46)],
    },
    Territory {
        name: "PCA",
        tissues: CEREBRUM,
        centre: (0.52, 0.68),
        sides: &[(0.0, -1.0, -0.46), (1.0, 0.0, 0.72)],
    },
    Territory {
        name: "vertebrobasilar",
        tissues: &[CB_GREY, CB_WHITE],
        centre: (0.25, 0.70),
        sides: &[],
    },
];

pub fn apply(ctx: &mut Ctx) -> Result<()> {
    let Anat::Brain(brain) = ctx.anat else {
        return Err(Error::Runtime("patient_twin: stroke needs a brain".into()));
    };
    let stage = match &ctx.spec.stage {
        Some(s) => s.as_str(),
        None => STAGES[ctx.draws.below(STAGES.len())],
    };
    let state = match stage {
        "acute" => ACUTE,
        "subacute" => SUBACUTE,
        _ => CHRONIC,
    };
    if ctx.spec.hours.is_some() && state != ACUTE {
        return Err(Error::Value(format!(
            "patient_twin: hours applies to the acute stage, not '{stage}'"
        )));
    }
    let hours = ctx.spec.hours.unwrap_or_else(|| ctx.draws.range(1.0, 9.0));
    if !(0.0..=9.0).contains(&hours) {
        return Err(Error::Value(format!(
            "patient_twin: acute stroke hours must be in 0..=9, got {hours}"
        )));
    }
    let territory = match &ctx.spec.territory {
        Some(name) => TERRITORIES.iter().find(|t| t.name == name).ok_or_else(|| {
            let known = TERRITORIES.map(|t| t.name);
            Error::Value(format!(
                "patient_twin: unknown territory '{name}'; known {known:?}"
            ))
        })?,
        None => &TERRITORIES[ctx.draws.below(TERRITORIES.len())],
    };
    let severity = ctx
        .spec
        .severity
        .unwrap_or_else(|| ctx.draws.range(0.2, 0.9));
    let side = ctx.draws.side();
    let radius = 8.0 + 24.0 * severity;
    let [a, b, _] = brain.pial;
    let low = brain.low && territory.tissues.contains(&CB_GREY);
    let centre = match low {
        true => [
            side * territory.centre.0 * a,
            brain.cerebellum.c[1],
            brain.fossa(),
        ],
        false => [side * territory.centre.0 * a, territory.centre.1 * b, 0.0],
    };
    let phase = ctx.draws.range(0.0, std::f64::consts::TAU);
    let mut cons = vec![
        Con::Folded {
            c: centre,
            a: [radius, radius * 1.15, radius * 0.8],
            depth: 0.25,
            count: 4.0,
            phase,
            sharp: 1.0,
        },
        Con::Half {
            nx: -side,
            ny: 0.0,
            d: -0.5,
        },
    ];
    let planes: Vec<[f64; 3]> = std::iter::once([-side, 0.0, -0.5])
        .chain(
            territory
                .sides
                .iter()
                .map(|&(sx, sy, d)| [side * sx / a, sy / b, d]),
        )
        .collect();
    cons.extend(
        planes[1..]
            .iter()
            .map(|&[nx, ny, d]| Con::Half { nx, ny, d }),
    );
    ctx.scene.push(Prim {
        tissue: None,
        state: Some(state),
        over: mask(territory.tissues),
        cons,
    });
    ctx.course.hours = if state == ACUTE { hours } else { 0.0 };

    put(ctx.record, "stage", Rec::S(stage.into()));
    if state == ACUTE {
        put(ctx.record, "hours", Rec::F(hours));
    }
    put(ctx.record, "territory", Rec::S(territory.name.into()));
    put(
        ctx.record,
        "side",
        Rec::S(
            if side > 0.0 {
                "positive_x"
            } else {
                "negative_x"
            }
            .into(),
        ),
    );
    put(ctx.record, "severity", Rec::F(severity));
    put(ctx.record, "radius_mm", Rec::F(radius));
    put(ctx.record, "centre_mm", floats(&centre));
    put(
        ctx.record,
        "territory_half_planes",
        Rec::L(planes.iter().map(|p| floats(p)).collect()),
    );
    Ok(())
}
