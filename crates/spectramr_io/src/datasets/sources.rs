//! The dataset sources, declared once by `sources!`: a name, how it builds (one family, or a kind
//! whose option picks one of several, `kinds::By`), the options it reads (`Spec`, bound by `Options`
//! over `Args`) and what its Python owner serves that it does not yet (`Planned`, a kind's per
//! member). The names a shell may pass live in the specs and nowhere else; `listing()` serves them
//! to `plane_table()` and the Python table. An old source name a kind absorbed raises naming its
//! replacement (`retired`), any other unknown name raises, and `table_fault` names a row or retired
//! name the table cannot serve.

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
use super::super::sample::args::{Spec, Ty};
use super::family::{Family, Planned};
use super::heads::{self, Given, Head, NO_HEAD};
use super::kinds::{Build, By, build, kind_fault};
use super::options::Options;
use super::retired::{self, Retired};
use super::{specs_files as f, specs_m4raw as m, specs_synth as s};

/// How a source builds its family.
#[derive(Clone, Copy)]
pub enum Make {
    One(Build),
    By(&'static By),
}
use Make::One;

/// One dataset source.
#[derive(Clone, Copy)]
pub struct Source {
    pub name: &'static str,
    pub spec: &'static Spec,
    pub make: Make,
    pub planned: Option<&'static Planned>,
    /// The stages every item of this source passes through first (`heads`).
    pub head: &'static [Head],
}

const NOTHING_PLANNED: Option<&Planned> = None;

/// `name => make, SPEC, planned[, head HEADS];` per source, in the order `plane_table()` lists
/// them; a row without `head` requires no head stage.
macro_rules! sources {
    ( $( $name:literal => $make:expr, $spec:path, $planned:expr $(, head $head:expr)?; )* ) => {
        pub const SOURCES: &[Source] = &[
            $( Source {
                name: $name,
                spec: &$spec,
                make: $make,
                planned: $planned,
                head: sources!(@head $($head)?),
            }, )*
        ];
    };
    (@head) => { NO_HEAD };
    (@head $head:expr) => { $head };
}

sources! {
    "flow_synthetic" => One(build::<super::flow::Flow>), s::FLOW_SYNTHETIC, NOTHING_PLANNED;
    "pde_burgers" => One(build::<super::burgers::Burgers>), s::PDE_BURGERS, NOTHING_PLANNED;
    "pde_darcy" => One(build::<super::darcy::Darcy>), s::PDE_DARCY, NOTHING_PLANNED;
    "universal_fastmri_h5" => One(build::<super::kspace_h5::Universal>),
        f::UNIVERSAL_FASTMRI_H5, Some(&super::planned::UNIVERSAL),
        head f::UNIVERSAL_FASTMRI_H5_HEAD;
    "volume" => Make::By(&super::kinds_volume::VOLUME), f::VOLUME, NOTHING_PLANNED, head f::VOLUME_HEAD;
    "dicom_series" => One(build::<super::universal_image::DicomSeries>), f::DICOM_SERIES,
        NOTHING_PLANNED;
    "m4raw_group" => Make::By(&super::m4raw_group::kind::M4RAW_GROUP), m::M4RAW_GROUP, NOTHING_PLANNED,
        head m::M4RAW_GROUP_HEADS;
    "slice_npy" => One(build::<super::slice_npy::SliceNpy>), f::SLICE_NPY,
        Some(&super::planned::SLICE);
    "png_paired" => One(build::<super::png_pair::PngPair>), f::PNG_PAIRED, NOTHING_PLANNED,
        head f::PNG_PAIRED_HEAD;
    "bart_kspace" => One(build::<super::bart::Bart>), f::BART_KSPACE, NOTHING_PLANNED,
        head f::BART_KSPACE_HEAD;
    "bart_kspace_radial" => One(build::<super::bart_radial::BartRadial>), f::BART_KSPACE_RADIAL,
        NOTHING_PLANNED, head f::BART_KSPACE_RADIAL_HEAD;
    "ismrmrd" => One(build::<super::ismrmrd::IsmrmrdSource>), f::ISMRMRD, NOTHING_PLANNED,
        head f::ISMRMRD_HEAD;
    "synthetic" => One(build::<super::synthetic::Synthetic>), s::SYNTHETIC, NOTHING_PLANNED;
    "preprocessed" => One(build::<super::preprocessed::Preprocessed>), f::PREPROCESSED,
        NOTHING_PLANNED;
    "meta_eval_clean_refs" => One(build::<super::clean_refs::CleanRefs>),
        f::META_EVAL_CLEAN_REFS, Some(&super::planned::META_EVAL_CLEAN_REFS);
}

/// What is wrong with `rows` and `retired` as a table, or `None`: a name two rows or retired names
/// share, a spec that names another source, an option a spec lists twice, a kind its members cannot
/// serve (`kind_fault`), or a retired name whose kind, option or member the rows do not have.
pub fn table_fault(rows: &[Source], retired: &[Retired]) -> Option<String> {
    let mut seen: Vec<&str> = Vec::new();
    for name in rows
        .iter()
        .map(|r| r.name)
        .chain(retired.iter().map(|r| r.name))
    {
        if seen.contains(&name) {
            return Some(format!("source {name:?} is declared twice"));
        }
        seen.push(name);
    }
    for r in rows {
        if r.spec.name != r.name {
            let named = r.spec.name;
            return Some(format!("source {:?} carries the spec of {named:?}", r.name));
        }
        let names = r.spec.names();
        if let Some(d) = names
            .iter()
            .enumerate()
            .find(|(j, n)| names[..*j].contains(n))
        {
            return Some(format!("source {:?} lists option {:?} twice", r.name, d.1));
        }
        if let Some(fault) = heads::heads_fault(r.name, r.spec, r.head) {
            return Some(fault);
        }
        if let Some(fault) = member_fault(r) {
            return Some(fault);
        }
        if let Make::By(by) = r.make
            && let Some(fault) = kind_fault(r.spec, by)
        {
            return Some(fault);
        }
    }
    retired.iter().find_map(|old| {
        let by = rows
            .iter()
            .find(|r| r.name == old.kind)
            .and_then(|r| match r.make {
                Make::By(by) => Some(by),
                One(_) => None,
            });
        let served = by.is_some_and(|by| {
            by.option == old.option && by.members.iter().any(|m| m.value == old.value)
        });
        (!served).then(|| {
            format!(
                "retired {:?} names {:?} with {}={:?}, which the table does not serve",
                old.name, old.kind, old.option, old.value
            )
        })
    })
}

/// A head of `r` scoped to a member that `r` does not have: any member on a one-family row.
fn member_fault(r: &Source) -> Option<String> {
    let h = r.head.iter().find(|h| match (h.member, r.make) {
        (None, _) => false,
        (Some(_), One(_)) => true,
        (Some(m), Make::By(by)) => by.members.iter().all(|x| x.value != m),
    })?;
    Some(format!(
        "source {:?} head stage {:?} is scoped to member {:?}, which the source does not have",
        r.name,
        h.stage,
        h.member.unwrap_or_default()
    ))
}

/// What `source` plans for `options`: a kind's, that of the member `options` pick.
fn planned_of(source: &Source, options: &[(String, Meta)]) -> Option<&'static Planned> {
    match source.make {
        One(_) => source.planned,
        Make::By(by) => by.picked_member(options).and_then(|m| m.planned),
    }
}

/// The source (kind) names, in the table's order.
pub fn names() -> Vec<&'static str> {
    SOURCES.iter().map(|s| s.name).collect()
}

/// Every name a call may use, each with the options it reads as `(name, required, type)`.
pub fn listing() -> Vec<Listed> {
    listing_of(SOURCES)
}

/// A name a call may use and its options as `(name, required, type)`.
pub type Listed = (&'static str, Vec<(&'static str, bool, Ty)>);

/// `listing()` of the table `rows`.
pub fn listing_of(rows: &[Source]) -> Vec<Listed> {
    rows.iter()
        .map(|s| {
            let opts = s.spec.options.iter().map(|o| (o.name, o.required, o.ty));
            (s.name, opts.collect())
        })
        .collect()
}

/// `name`'s row; a retired name raises naming its replacement.
fn resolve(name: &str) -> Result<&'static Source> {
    if let Some(e) = retired::refusal(name) {
        return Err(e);
    }
    SOURCES.iter().find(|s| s.name == name).ok_or_else(|| {
        Error::Value(format!(
            "unknown dataset family {name:?}; known: {:?}",
            names()
        ))
    })
}

/// The options `name` reads, each with its type and whether it is required.
pub fn spec(name: &str) -> Result<&'static Spec> {
    Ok(resolve(name)?.spec)
}

/// The option that picks `name`'s member and the members; `None` for a one-family source.
pub fn by(name: &str) -> Result<Option<&'static By>> {
    Ok(match resolve(name)?.make {
        One(_) => None,
        Make::By(by) => Some(by),
    })
}

/// The stages `name` requires at its head (a kind's: every member's).
pub fn head(name: &str) -> Result<Vec<Head>> {
    Ok(resolve(name)?.head.to_vec())
}

/// The family `name` built from `options`, every option read or refused, and what each of its head
/// stages is given (`heads::split`, which takes the `head.` options). A planned option is refused
/// before any other option is read, `head.` ones included, as the owners' shells refused it first.
pub fn parse_with_heads(
    name: &str,
    options: &[(String, Meta)],
) -> Result<(Box<dyn Family>, Given)> {
    let source = resolve(name)?;
    if let Some(p) = planned_of(source, options) {
        p.refuse(options)?;
    }
    let member = match source.make {
        One(_) => None,
        Make::By(by) => by.picked(options),
    };
    let served: Vec<Head> = source
        .head
        .iter()
        .filter(|h| h.serves(member))
        .copied()
        .collect();
    let (own, given) = heads::split(name, &served, options)?;
    let family = match source.make {
        One(make) => {
            let o = Options::new(source.spec, &own)?;
            let family = make(&o)?;
            o.finish()?;
            family
        }
        Make::By(by) => by.parse(source.spec, &own)?,
    };
    Ok((family, given))
}

/// The family `name` built from `options` (`parse_with_heads` without the heads).
pub fn parse(name: &str, options: &[(String, Meta)]) -> Result<Box<dyn Family>> {
    Ok(parse_with_heads(name, options)?.0)
}

/// Refuses `options`, which a shell passes only when its owner serves them and the family does
/// not: the first planned one raises `Unsupported`; a name the family does not plan raises. Under
/// a kind, `options` carry the picking option, whose member's plan applies.
pub fn refuse(name: &str, options: &[(String, Meta)]) -> Result<()> {
    let source = resolve(name)?;
    let by = match source.make {
        One(_) => None,
        Make::By(by) => Some(by.option),
    };
    if let (Make::By(kind), Some(option)) = (source.make, by)
        && kind.picked_member(options).is_none()
    {
        let values: Vec<&str> = kind.members.iter().map(|m| m.value).collect();
        return Err(Error::Value(format!(
            "{name} plans per member; give {option} as one of {values:?}"
        )));
    }
    let planned = planned_of(source, options);
    let names: Vec<&str> = planned
        .map_or(&[][..], |p| p.options)
        .iter()
        .map(|o| o.0)
        .collect();
    let unplanned: Vec<&str> = options
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| !names.contains(n) && Some(*n) != by)
        .collect();
    if !unplanned.is_empty() {
        return Err(Error::Value(format!(
            "{name} plans no option(s) {unplanned:?}; it plans {names:?}"
        )));
    }
    match planned {
        Some(p) => p.refuse(options),
        None => Ok(()),
    }
}
