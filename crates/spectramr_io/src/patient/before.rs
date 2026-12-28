//! What the diseases of a patient change before its anatomy is drawn: how a heart works, how much tissue a
//! brain has lost, which structures are drawn. Lesions are painted afterwards.

use super::atrophy::{self, Loss};
use super::diseases::Part;
use super::ventricle::{self, Region};
use super::{Spec, cardiomyopathy, detail, heart, refuse};
use crate::core::error::Result;

/// The changes that an anatomy reads beside its [`Spec`].
#[derive(Clone, Copy, Debug, Default)]
pub struct Before {
    /// The part of a ventricle's wall that moves or is built differently.
    pub region: Option<Region>,
    pub loss: Loss,
}

/// `spec` as the anatomy is built from it, and the changes of its diseases.
pub(super) fn prepare(spec: &Spec, anatomy: &str, parts: &[Part]) -> Result<(Spec, Before)> {
    let named = |name: &str| parts.iter().find(|p| p.row.name == name);
    let hit = named("infarct");
    ventricle::belongs(spec, anatomy, hit.is_some())?;
    let mut own = spec.clone();
    own.details = detail::all(spec, anatomy, parts)?;
    let mut before = Before {
        region: hit.map(|p| heart::region(&p.spec, &mut p.draws())),
        loss: named("dementia").map_or(Loss::default(), |p| atrophy::loss(&p.spec, &mut p.draws())),
    };
    let works = parts.iter().filter_map(|p| {
        let of = cardiomyopathy::KINDS
            .iter()
            .find(|k| k.name == p.row.name)?;
        Some((of, cardiomyopathy::severity(&p.spec, &mut p.draws())))
    });
    for (kind, severity) in works {
        if own.heart.is_some() || hit.is_some() {
            return refuse(format!(
                "{} sets how the heart works: give it without heart=, an infarct or another cardiomyopathy",
                kind.name
            ));
        }
        let (function, region) = (kind.works)(severity);
        (own.heart, before.region) = (Some(function), region);
    }
    Ok((own, before))
}
