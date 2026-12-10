//! The dataset sources, declared once by `sources!`: a name, how it builds (one family, or a kind
//! whose option picks one of several, `kinds::By`), the options it reads (`Spec`, bound by `Options`
//! over `Args`) and what its Python owner serves that it does not yet (`Planned`). An old source
//! name that a kind absorbed is a `kinds::Alias` and builds the same family. The names a shell may
//! pass live in the specs and nowhere else; `listing()` serves them to `plane_table()` and the
//! Python table. An unknown name raises, and `table_fault` names a row or alias the table cannot
//! serve.

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
use super::super::sample::args::{Opt, Spec, Ty};
use super::family::{Family, Planned};
use super::heads::{self, Given, Head, NO_HEAD};
use super::kinds::{ALIASES, Alias, Build, By, build, kind_fault, member_listing};
use super::options::Options;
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
/// them; a row without `head` requires no head stage. An alias of a kind has the kind's heads.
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
    "volume" => Make::By(&super::kinds::VOLUME), f::VOLUME, NOTHING_PLANNED;
    "dicom_series" => One(build::<super::universal_dicom::DicomSeries>), f::DICOM_SERIES,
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
    "fmri_volume" => One(build::<super::fmri_volume::FmriVolume>), f::FMRI_VOLUME,
        Some(&super::planned::CORTICAL_SURFACE), head f::FMRI_VOLUME_HEAD;
    "cine" => One(build::<super::cine::Cine>), f::CINE, NOTHING_PLANNED;
    "unpaired_domain" => One(build::<super::unpaired::Unpaired>), f::UNPAIRED_DOMAIN,
        Some(&super::planned::UNPAIRED_DOMAIN);
    "quantitative" => One(build::<super::quantitative::Quantitative>), f::QUANTITATIVE,
        NOTHING_PLANNED, head f::QUANTITATIVE_HEAD;
    "preprocessed" => One(build::<super::preprocessed::Preprocessed>), f::PREPROCESSED,
        NOTHING_PLANNED;
    "meta_eval_clean_refs" => One(build::<super::clean_refs::CleanRefs>),
        f::META_EVAL_CLEAN_REFS, Some(&super::planned::META_EVAL_CLEAN_REFS);
}

/// What is wrong with `rows` and `aliases` as a table, or `None`: a name two rows or aliases share,
/// a spec that names another source, an option a spec lists twice, a kind its members cannot serve
/// (`kind_fault`), an alias of no kind or member, or one that renames another kind's options.
pub fn table_fault(rows: &[Source], aliases: &[Alias]) -> Option<String> {
    let mut seen: Vec<&str> = Vec::new();
    for name in rows
        .iter()
        .map(|r| r.name)
        .chain(aliases.iter().map(|a| a.spec.name))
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
    for a in aliases {
        let name = a.spec.name;
        let Some((kind, Make::By(by))) =
            rows.iter().find(|r| r.name == a.kind).map(|r| (r, r.make))
        else {
            return Some(format!(
                "alias {name:?} names {:?}, which is no kind",
                a.kind
            ));
        };
        if by.members.iter().all(|m| m.value != a.member) {
            return Some(format!(
                "alias {name:?} fixes {:?}, no member of {:?}",
                a.member, a.kind
            ));
        }
        let (x, y): (&[Opt], &[Opt]) = (a.spec.options, kind.spec.options);
        let same = x.len() == y.len()
            && x.iter()
                .zip(y)
                .all(|(p, q)| p.name == q.name && p.ty == q.ty && p.required == q.required);
        if !same {
            return Some(format!(
                "alias {name:?} does not carry the options of {:?}",
                a.kind
            ));
        }
    }
    None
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

/// The member of a kind row `options` pick (`By::picked`, the family's own rule), or `alias` fixes.
fn picked<'o>(
    source: &Source,
    alias: Option<&'static Alias>,
    options: &'o [(String, Meta)],
) -> Option<&'o str> {
    match (alias, source.make) {
        (Some(a), _) => Some(a.member),
        (None, One(_)) => None,
        (None, Make::By(by)) => by.picked(options),
    }
}

/// The source (kind) names, in the table's order.
pub fn names() -> Vec<&'static str> {
    SOURCES.iter().map(|s| s.name).collect()
}

/// Every name a call may use, kinds then aliases, each with the options it reads as
/// `(name, required, type)`: a kind's spec, or an alias's member under the kind's types.
pub fn listing() -> Vec<Listed> {
    listing_of(SOURCES, ALIASES)
}

/// A name a call may use and its options as `(name, required, type)`.
pub type Listed = (&'static str, Vec<(&'static str, bool, Ty)>);

/// `listing()` of the table `rows` and `aliases`; an alias of no kind in `rows` is left out.
pub fn listing_of(rows: &[Source], aliases: &[Alias]) -> Vec<Listed> {
    let mut out: Vec<_> = rows
        .iter()
        .map(|s| {
            let opts = s.spec.options.iter().map(|o| (o.name, o.required, o.ty));
            (s.name, opts.collect())
        })
        .collect();
    for a in aliases {
        let Some(src) = rows.iter().find(|r| r.name == a.kind) else {
            continue;
        };
        if let Make::By(by) = src.make
            && let Some(m) = by.members.iter().find(|m| m.value == a.member)
        {
            out.push((a.spec.name, member_listing(src.spec, m)));
        }
    }
    out
}

/// `name`'s row, and its alias when `name` is an old source name.
fn resolve(name: &str) -> Result<(&'static Source, Option<&'static Alias>)> {
    let alias = ALIASES.iter().find(|a| a.spec.name == name);
    let kind = alias.map_or(name, |a| a.kind);
    match SOURCES.iter().find(|s| s.name == kind) {
        Some(s) => Ok((s, alias)),
        None => {
            let mut known = names();
            known.extend(ALIASES.iter().map(|a| a.spec.name));
            Err(Error::Value(format!(
                "unknown dataset family {name:?}; known: {known:?}"
            )))
        }
    }
}

/// The options `name` reads, each with its type and whether it is required (an alias: its
/// kind's, under the alias's name).
pub fn spec(name: &str) -> Result<&'static Spec> {
    let (source, alias) = resolve(name)?;
    Ok(alias.map_or(source.spec, |a| &a.spec))
}

/// The stages `name` requires at its head: a kind's, every one; an alias's, those of its member.
pub fn head(name: &str) -> Result<Vec<Head>> {
    let (source, alias) = resolve(name)?;
    let member = alias.map(|a| a.member);
    Ok(source
        .head
        .iter()
        .filter(|h| alias.is_none() || h.serves(member))
        .copied()
        .collect())
}

/// The family `name` built from `options`, every option read or refused, and what each of its head
/// stages is given (`heads::split`, which takes the `head.` options). A planned option is refused
/// before any other option is read, `head.` ones included, as the owners' shells refused it first.
/// An alias builds its kind with its member fixed ahead of `options`, and has its kind's heads.
pub fn parse_with_heads(
    name: &str,
    options: &[(String, Meta)],
) -> Result<(Box<dyn Family>, Given)> {
    let (source, alias) = resolve(name)?;
    if let Some(p) = alias.map_or(source.planned, |a| a.planned) {
        p.refuse(options)?;
    }
    let member = picked(source, alias, options);
    let served: Vec<Head> = source
        .head
        .iter()
        .filter(|h| h.serves(member))
        .copied()
        .collect();
    let (own, given) = heads::split(name, &served, options)?;
    let family = match (source.make, alias) {
        (One(make), _) => {
            let o = Options::new(source.spec, &own)?;
            let family = make(&o)?;
            o.finish()?;
            family
        }
        (Make::By(by), None) => by.parse(source.spec, &own, false)?,
        (Make::By(by), Some(a)) => {
            let mut all = vec![(by.option.to_owned(), Meta::Str(a.member.into()))];
            all.extend(own);
            by.parse(&a.spec, &all, true)?
        }
    };
    Ok((family, given))
}

/// The family `name` built from `options` (`parse_with_heads` without the heads).
pub fn parse(name: &str, options: &[(String, Meta)]) -> Result<Box<dyn Family>> {
    Ok(parse_with_heads(name, options)?.0)
}

/// Refuses `options`, which a shell passes only when its owner serves them and the family does
/// not: the first planned one raises `Unsupported`; a name the family does not plan raises.
pub fn refuse(name: &str, options: &[(String, Meta)]) -> Result<()> {
    let (source, alias) = resolve(name)?;
    let planned = alias.map_or(source.planned, |a| a.planned);
    let names: Vec<&str> = planned
        .map_or(&[][..], |p| p.options)
        .iter()
        .map(|o| o.0)
        .collect();
    let unplanned: Vec<&str> = options
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| !names.contains(n))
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
