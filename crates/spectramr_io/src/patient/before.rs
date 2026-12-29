//! What the diseases of a patient change before its anatomy is drawn: how a heart works, how much tissue a
//! brain has lost, which structures are drawn. Lesions are painted afterwards.

use super::atrophy::{self, Loss};
use super::diseases::Part;
use super::draw::{Draws, Rec, put};
use super::spine_disease::{self, Slip};
use super::torso::change::{self, Change};
use super::ventricle::{self, Region};
use super::{Ctx, Spec, cardiomyopathy, detail, heart, refuse};
use crate::core::error::Result;

/// The changes that an anatomy reads beside its [`Spec`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Before {
    /// The part of a ventricle's wall that moves or is built differently.
    pub region: Option<Region>,
    pub loss: Loss,
    /// The size of the organs of an abdomen or a pelvis.
    pub change: Change,
    pub slip: Slip,
}

/// How far a disease of a whole organ has gone, the same before and after the organ is drawn.
pub(super) fn severity(spec: &Spec, draws: &mut Draws) -> f64 {
    let drawn = draws.range(0.2, 1.0);
    spec.severity.unwrap_or(drawn)
}

/// The organ is drawn already: only the record is left.
pub(super) fn apply(ctx: &mut Ctx) -> Result<()> {
    let severity = severity(ctx.spec, &mut ctx.draws);
    put(ctx.record, "severity", Rec::F(severity));
    if let Some(stage) = &ctx.spec.stage {
        put(ctx.record, "stage", Rec::S(stage.clone()));
    }
    Ok(())
}

/// The diseases that change the shape of a brain, each with its [`Loss`].
type Shapes = fn(&Part) -> Loss;
const SHAPES: [(&str, Shapes); 3] = [
    ("dementia", |p| {
        let stage = p.spec.stage.as_deref();
        atrophy::loss(severity(&p.spec, &mut p.draws()), stage)
    }),
    ("hydrocephalus", |p| {
        atrophy::hydrocephalus(severity(&p.spec, &mut p.draws()))
    }),
    ("epilepsy_sclerosis", |p| {
        let mut draws = p.draws();
        let s = severity(&p.spec, &mut draws);
        atrophy::one_sided(s, draws.side())
    }),
];

fn loss(parts: &[Part]) -> Result<Loss> {
    let mut found = SHAPES.iter().filter_map(|(name, of)| {
        parts
            .iter()
            .find(|p| p.row.name == *name)
            .map(|p| (name, of(p)))
    });
    let Some((first, loss)) = found.next() else {
        return Ok(Loss::default());
    };
    match found.next() {
        None => Ok(loss),
        Some((other, _)) => refuse(format!(
            "{first} and {other} both set the shape of the brain; give one of them"
        )),
    }
}

/// `spec` as the anatomy is built from it, and the changes of its diseases.
pub(super) fn prepare(spec: &Spec, anatomy: &str, parts: &[Part]) -> Result<(Spec, Before)> {
    let named = |name: &str| parts.iter().find(|p| p.row.name == name);
    let hit = named("infarct");
    ventricle::belongs(spec, anatomy, hit.is_some())?;
    let mut own = spec.clone();
    own.details = detail::all(spec, anatomy, parts)?;
    let names: Vec<&str> = parts.iter().map(|p| p.row.name).collect();
    change::check(&names)?;
    let grown = parts.iter().filter(|p| change::changes(p.row.name));
    let mut before = Before {
        change: change::of(grown.map(|p| (p.row.name, severity(&p.spec, &mut p.draws())))),
        region: hit.map(|p| heart::region(&p.spec, &mut p.draws())),
        loss: loss(parts)?,
        slip: named("spondylolisthesis").map_or(Slip::default(), spine_disease::slip),
    };
    let works = parts.iter().filter_map(|p| {
        let of = cardiomyopathy::KINDS
            .iter()
            .find(|k| k.name == p.row.name)?;
        Some((of, severity(&p.spec, &mut p.draws())))
    });
    for (kind, severity) in works {
        let (function, region) = (kind.works)(severity);
        if own.heart.is_some() || (hit.is_some() && region.is_some()) {
            return refuse(format!(
                "{} sets how the heart works: give it without heart= or another cardiomyopathy, and an infarct \
                 only with a dilated one",
                kind.name
            ));
        }
        // The territory of an infarct moves less in a wide heart too.
        (own.heart, before.region) = (Some(function), region.or(before.region));
    }
    Ok((own, before))
}
