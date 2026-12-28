//! Hypertrophic and dilated cardiomyopathy as a different ventricle: its wall, its cavity and its ejection
//! fraction, through the same [`Function`] that a caller may give. The numbers are assumptions within
//! what the names mean: a wall of 15 mm and more, a wide cavity that ejects less than 45 %.

use super::draw::{Draws, Rec, put};
use super::ventricle::{Function, Motion, Region, SCAR};
use super::{Ctx, Spec};
use crate::core::error::Result;
use std::f64::consts::PI;

pub(super) struct Kind {
    pub name: &'static str,
    /// The work of the heart and the wall that differs, at a severity.
    pub works: fn(f64) -> (Function, Option<Region>),
}

const HEALTHY: Function = Function {
    ejection: None,
    cavity: 1.0,
    wall: 1.0,
    region: Motion::Graded,
    scar: SCAR,
    border_deg: 40.0,
};

pub(super) const KINDS: [Kind; 2] = [
    Kind {
        name: "hypertrophic_cardiomyopathy",
        // The septum, where the right ventricle lies, thickens into the cavity and contracts less.
        works: |severity| {
            let septum = Region {
                mid: PI,
                half: 50f64.to_radians(),
                depth: 1.0,
                chronic: false,
                thick: Some(1.5 + 0.8 * severity),
            };
            let work = Function {
                cavity: 0.92,
                wall: 1.1,
                region: Motion::Share(0.6),
                ..HEALTHY
            };
            (work, Some(septum))
        },
    },
    Kind {
        name: "dilated_cardiomyopathy",
        works: |severity| {
            let ejection = 0.45 - 0.3 * severity;
            let work = Function {
                ejection: Some((ejection, ejection)),
                cavity: 1.15 + 0.4 * severity,
                wall: 1.0 - 0.2 * severity,
                ..HEALTHY
            };
            (work, None)
        },
    },
];

pub(super) fn severity(spec: &Spec, draws: &mut Draws) -> f64 {
    let drawn = draws.range(0.2, 1.0);
    spec.severity.unwrap_or(drawn)
}

/// The heart is drawn already: only the record is left.
pub(super) fn apply(ctx: &mut Ctx) -> Result<()> {
    let severity = severity(ctx.spec, &mut ctx.draws);
    put(ctx.record, "severity", Rec::F(severity));
    Ok(())
}
