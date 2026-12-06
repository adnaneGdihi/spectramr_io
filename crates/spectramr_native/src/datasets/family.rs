//! The dataset families behind `DatasetIndex`, one per Python owner. A family reads its options
//! by name with no defaults (`parse`), derives build-time values for the entries (`derive`) and
//! serves item `i` (`item`), from the steps in `steps`, `held` and `coil`. The registry maps a
//! family name to its constructor and the options it does not serve yet (`Planned`); an unknown
//! name raises. A family that draws says so (`draws`) and keys its draws on the active draw
//! scope's root and pass (`Key`, as the plane stages do).

use super::super::core::error::{Error, Result};
use super::super::sample::Meta;
use super::super::sample::pyrepr::scalar_repr;
pub use super::super::transforms::stage::{DrawKey, Missing};
use super::index::Entry;
use super::item::Item;
use super::options::Options;

/// The active draw scope's key, or why there is none.
pub type Key = std::result::Result<DrawKey, Missing>;

pub trait Family: Send + Sync {
    /// The family from the index's options; a name it does not read raises after it returns.
    fn parse(o: &Options<'_>) -> Result<Self>
    where
        Self: Sized;
    /// Values each entry derives from its files at build (no samples read); none by default.
    fn derive(&self, _entries: &mut [Entry]) -> Result<()> {
        Ok(())
    }
    /// Whether `item` reads `key`; when false the binding passes `Missing::Scope` unread.
    fn draws(&self) -> bool {
        false
    }
    /// Item `i`, which is entry `e` of the index, drawing (if it draws) under `key`.
    fn item(&self, i: usize, e: &Entry, key: &Key) -> Result<Item>;
}

/// What a family's Python owner serves that the family does not yet: the plane class, the
/// owner's file under `data/datasets/`, and per option `(name, what)`, where `{value}` in `what`
/// is the given value's Python repr. A shell passes such an option only when it is refused.
pub struct Planned {
    pub class: &'static str,
    pub owner: &'static str,
    pub options: &'static [(&'static str, &'static str)],
}

impl Planned {
    /// The first option of `self.options` (in its order) that `options` gives, refused by name.
    fn refuse(&self, options: &[(String, Meta)]) -> Result<()> {
        for (name, what) in self.options {
            let Some((_, v)) = options.iter().find(|(n, _)| n == name) else {
                continue;
            };
            let value = scalar_repr(v).unwrap_or_else(|| format!("{v:?}"));
            return Err(Error::Unsupported(format!(
                "plane {}: {} is not ported yet (data/datasets/{} serves it); see the port \
                 table in native/README.md.",
                self.class,
                what.replace("{value}", &value),
                self.owner
            )));
        }
        Ok(())
    }
}

type Build = fn(&Options<'_>) -> Result<Box<dyn Family>>;

fn build<F: Family + 'static>(o: &Options<'_>) -> Result<Box<dyn Family>> {
    Ok(Box::new(F::parse(o)?))
}

const NOTHING_PLANNED: Option<&Planned> = None;

const REGISTRY: &[(&str, Build, Option<&Planned>)] = &[
    (
        "flow_synthetic",
        build::<super::flow::Flow>,
        NOTHING_PLANNED,
    ),
    (
        "pde_burgers",
        build::<super::burgers::Burgers>,
        NOTHING_PLANNED,
    ),
    (
        "pde_darcy",
        build::<super::darcy::Darcy>,
        NOTHING_PLANNED,
    ),
    (
        "universal_fastmri_h5",
        build::<super::kspace_h5::Universal>,
        Some(&super::planned::UNIVERSAL),
    ),
    (
        "universal_nifti",
        build::<super::nifti_volume::UniversalNifti>,
        Some(&super::planned::UNIVERSAL_NIFTI),
    ),
    (
        "bids_paired",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::BIDS_PAIRED),
    ),
    (
        "field_ref",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::FIELD_REF),
    ),
    (
        "oracle_bssfp",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::ORACLE_BSSFP),
    ),
    (
        "contrast_aware_paired",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::CONTRAST_AWARE_PAIRED),
    ),
    (
        "fmri_bold_series",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::FMRI_BOLD_SERIES),
    ),
    (
        "m4raw_repetition",
        build::<super::m4raw::M4Raw>,
        Some(&super::planned::M4RAW),
    ),
    (
        "m4raw_triplet",
        build::<super::m4raw_triplet::Triplet>,
        NOTHING_PLANNED,
    ),
    (
        "m4raw_repetition_triplet",
        build::<super::m4raw_rep_triplet::RepTriplet>,
        NOTHING_PLANNED,
    ),
    (
        "slice_npy",
        build::<super::slice_npy::SliceNpy>,
        Some(&super::planned::SLICE),
    ),
    (
        "png_paired",
        build::<super::png_pair::PngPair>,
        NOTHING_PLANNED,
    ),
    (
        "kspace_volume",
        build::<super::kspace_volume::KspaceVolume>,
        NOTHING_PLANNED,
    ),
];

/// The family names, in the registry's order.
pub fn names() -> Vec<&'static str> {
    REGISTRY.iter().map(|(n, _, _)| *n).collect()
}

fn row(name: &str) -> Result<&'static (&'static str, Build, Option<&'static Planned>)> {
    REGISTRY.iter().find(|(n, _, _)| *n == name).ok_or_else(|| {
        let known: Vec<&str> = REGISTRY.iter().map(|(n, _, _)| *n).collect();
        Error::Value(format!("unknown dataset family {name:?}; known: {known:?}"))
    })
}

/// The family `name` built from `options`, every option read or refused. A planned option is
/// refused before any other option is read, as the owners' shells refused it first.
pub fn parse(name: &str, options: &[(String, Meta)]) -> Result<Box<dyn Family>> {
    let (_, make, planned) = row(name)?;
    if let Some(p) = planned {
        p.refuse(options)?;
    }
    let o = Options::new(name, options);
    let family = make(&o)?;
    o.finish()?;
    Ok(family)
}

/// Refuses `options`, which a shell passes only when its owner serves them and the family does
/// not: the first planned one raises `Unsupported`; a name the family does not plan raises.
pub fn refuse(name: &str, options: &[(String, Meta)]) -> Result<()> {
    let (_, _, planned) = row(name)?;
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
