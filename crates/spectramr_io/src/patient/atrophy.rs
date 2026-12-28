//! Brain atrophy of dementia: wide ventricles and sulci, a thinner cortex, and hippocampi that shrink the most
//! with the temporal horns widening beside them. Every rate is an
//! assumption: a severity of 0.8 takes 24 % of the hippocampus.

use super::draw::{Draws, Rec, put};
use super::{Ctx, Spec};
use crate::core::error::Result;

/// Shares of the healthy sizes of the same patient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Loss {
    pub ventricle: f64,
    pub sulcus: f64,
    pub cortex: f64,
    /// Volume left of a hippocampus.
    pub hippocampus: f64,
    /// How far the surface of the brain has sunk, mm.
    pub sunk: f64,
}

impl Default for Loss {
    fn default() -> Self {
        Loss {
            ventricle: 1.0,
            sulcus: 1.0,
            cortex: 1.0,
            hippocampus: 1.0,
            sunk: 0.0,
        }
    }
}

fn severity(spec: &Spec, draws: &mut Draws) -> f64 {
    let drawn = draws.range(0.2, 1.0);
    spec.severity.unwrap_or(drawn)
}

pub(super) fn loss(spec: &Spec, draws: &mut Draws) -> Loss {
    let s = severity(spec, draws);
    Loss {
        ventricle: 1.0 + 0.7 * s,
        sulcus: 1.0 + 0.5 * s,
        cortex: 1.0 - 0.12 * s,
        hippocampus: 1.0 - 0.3 * s,
        sunk: 1.5 * s,
    }
}

/// The brain is drawn already: only the record is left.
pub(super) fn apply(ctx: &mut Ctx) -> Result<()> {
    let s = severity(ctx.spec, &mut ctx.draws);
    put(ctx.record, "severity", Rec::F(s));
    Ok(())
}
