//! The dataset sources, declared once by `sources!`: a name, the family that builds from it, the
//! options it reads (`Spec`, bound by `Options` over `Args`) and what its Python owner serves
//! that it does not yet (`Planned`). The names a shell may pass live in the specs and nowhere
//! else; `plane_table()` serves them. An unknown name raises, and `table_fault` names a row
//! whose spec belongs to another source, a name two rows share and an option a spec lists twice.

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
use super::super::sample::args::Spec;
use super::family::{Family, Planned};
use super::heads::{self, Given, Head, NO_HEAD};
use super::options::Options;
use super::{specs_files as f, specs_m4raw as m, specs_synth as s};

type Build = fn(&Options<'_>) -> Result<Box<dyn Family>>;

/// One dataset source.
#[derive(Clone, Copy)]
pub struct Source {
    pub name: &'static str,
    pub spec: &'static Spec,
    pub build: Build,
    pub planned: Option<&'static Planned>,
    /// The stages every item of this source passes through first (`heads`).
    pub head: &'static [Head],
}

fn build<F: Family + 'static>(o: &Options<'_>) -> Result<Box<dyn Family>> {
    Ok(Box::new(F::parse(o)?))
}

const NOTHING_PLANNED: Option<&Planned> = None;

/// `name => Family, SPEC, planned[, head HEADS];` per source, in the order `plane_table()` lists
/// them; a row without `head` requires no head stage.
macro_rules! sources {
    ( $( $name:literal => $ty:ty, $spec:path, $planned:expr $(, head $head:expr)?; )* ) => {
        pub const SOURCES: &[Source] = &[
            $( Source {
                name: $name,
                spec: &$spec,
                build: build::<$ty>,
                planned: $planned,
                head: sources!(@head $($head)?),
            }, )*
        ];
    };
    (@head) => { NO_HEAD };
    (@head $head:expr) => { $head };
}

sources! {
    "flow_synthetic" => super::flow::Flow, s::FLOW_SYNTHETIC, NOTHING_PLANNED;
    "pde_burgers" => super::burgers::Burgers, s::PDE_BURGERS, NOTHING_PLANNED;
    "pde_darcy" => super::darcy::Darcy, s::PDE_DARCY, NOTHING_PLANNED;
    "universal_fastmri_h5" => super::kspace_h5::Universal, f::UNIVERSAL_FASTMRI_H5,
        Some(&super::planned::UNIVERSAL);
    "universal_nifti" => super::nifti_volume::UniversalNifti, f::UNIVERSAL_NIFTI,
        Some(&super::planned::UNIVERSAL_NIFTI);
    "bids_paired" => super::nifti_volume::NiftiImages, f::BIDS_PAIRED,
        Some(&super::planned::BIDS_PAIRED);
    "field_ref" => super::nifti_volume::NiftiImages, f::FIELD_REF,
        Some(&super::planned::FIELD_REF);
    "oracle_bssfp" => super::nifti_volume::NiftiImages, f::ORACLE_BSSFP,
        Some(&super::planned::ORACLE_BSSFP);
    "contrast_aware_paired" => super::nifti_volume::NiftiImages, f::CONTRAST_AWARE_PAIRED,
        Some(&super::planned::CONTRAST_AWARE_PAIRED);
    "fmri_bold_series" => super::nifti_volume::NiftiImages, f::FMRI_BOLD_SERIES,
        Some(&super::planned::FMRI_BOLD_SERIES);
    "m4raw_repetition" => super::m4raw::M4Raw, m::M4RAW_REPETITION,
        Some(&super::planned::M4RAW);
    "m4raw_triplet" => super::m4raw_triplet::Triplet, m::M4RAW_TRIPLET, NOTHING_PLANNED;
    "m4raw_repetition_triplet" => super::m4raw_rep_triplet::RepTriplet,
        m::M4RAW_REPETITION_TRIPLET, NOTHING_PLANNED;
    "slice_npy" => super::slice_npy::SliceNpy, f::SLICE_NPY, Some(&super::planned::SLICE);
    "png_paired" => super::png_pair::PngPair, f::PNG_PAIRED, NOTHING_PLANNED,
        head f::PNG_PAIRED_HEAD;
    "bart_kspace" => super::bart::Bart, f::BART_KSPACE, Some(&super::planned::BART);
    "synthetic" => super::synthetic::Synthetic, s::SYNTHETIC, NOTHING_PLANNED;
    "kspace_volume" => super::kspace_volume::KspaceVolume, f::KSPACE_VOLUME, NOTHING_PLANNED;
    "fmri_volume" => super::fmri_volume::FmriVolume, f::FMRI_VOLUME,
        Some(&super::planned::CORTICAL_SURFACE);
    "cine" => super::cine::Cine, f::CINE, NOTHING_PLANNED;
    "unpaired_domain" => super::unpaired::Unpaired, f::UNPAIRED_DOMAIN,
        Some(&super::planned::UNPAIRED_DOMAIN);
    "quantitative" => super::quantitative::Quantitative, f::QUANTITATIVE, NOTHING_PLANNED,
        head f::QUANTITATIVE_HEAD;
    "preprocessed" => super::preprocessed::Preprocessed, f::PREPROCESSED, NOTHING_PLANNED;
    "meta_eval_clean_refs" => super::clean_refs::CleanRefs, f::META_EVAL_CLEAN_REFS,
        Some(&super::planned::META_EVAL_CLEAN_REFS);
}

/// What is wrong with `rows` as a table, or `None`: a name two rows share, a spec that names
/// another source, an option one spec lists twice.
pub fn table_fault(rows: &[Source]) -> Option<String> {
    for (i, r) in rows.iter().enumerate() {
        if rows[..i].iter().any(|p| p.name == r.name) {
            return Some(format!("source {:?} is declared twice", r.name));
        }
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
        if let Some(fault) = heads::heads_fault(r.name, r.head) {
            return Some(fault);
        }
    }
    None
}

/// The source names, in the table's order.
pub fn names() -> Vec<&'static str> {
    SOURCES.iter().map(|s| s.name).collect()
}

fn row(name: &str) -> Result<&'static Source> {
    SOURCES.iter().find(|s| s.name == name).ok_or_else(|| {
        let known = names();
        Error::Value(format!("unknown dataset family {name:?}; known: {known:?}"))
    })
}

/// The options `name` reads, each with its type and whether it is required.
pub fn spec(name: &str) -> Result<&'static Spec> {
    Ok(row(name)?.spec)
}

/// The stages `name` requires at its head.
pub fn head(name: &str) -> Result<&'static [Head]> {
    Ok(row(name)?.head)
}

/// The family `name` built from `options`, every option read or refused, and what each of its
/// head stages is given (`heads::split`). A planned option is refused before any other option is
/// read, as the owners' shells refused it first.
pub fn parse_with_heads(
    name: &str,
    options: &[(String, Meta)],
) -> Result<(Box<dyn Family>, Given)> {
    let source = row(name)?;
    let (own, given) = heads::split(name, source.spec, source.head, options)?;
    if let Some(p) = source.planned {
        p.refuse(&own)?;
    }
    let o = Options::new(source.spec, &own)?;
    let family = (source.build)(&o)?;
    o.finish()?;
    Ok((family, given))
}

/// The family `name` built from `options` (`parse_with_heads` without the heads).
pub fn parse(name: &str, options: &[(String, Meta)]) -> Result<Box<dyn Family>> {
    Ok(parse_with_heads(name, options)?.0)
}

/// Refuses `options`, which a shell passes only when its owner serves them and the family does
/// not: the first planned one raises `Unsupported`; a name the family does not plan raises.
pub fn refuse(name: &str, options: &[(String, Meta)]) -> Result<()> {
    let planned = row(name)?.planned;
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
