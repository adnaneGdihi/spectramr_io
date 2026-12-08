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
use super::index::{Entry, Index};
use super::item::Item;
use super::options::{Decl, Options};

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
    /// Item `i` of `index`. A family that substitutes a skipped group overrides this.
    fn item_at(&self, index: &Index, i: usize, key: &Key) -> Result<Item> {
        self.item(i, index.entry(i)?, key)
    }
}

/// What a family's Python owner serves that the family does not yet: the plane class, the
/// owner's file under `data/datasets/`, and per option `(name, what)`, where `{value}` in `what`
/// is the given value's Python repr. A shell passes such an option only when it is refused.
pub struct Planned {
    pub class: &'static str,
    pub owner: &'static str,
    pub options: &'static [(&'static str, &'static str)],
}

/// The one refusal of `what` of plane `class`, which the owner `owner` serves and the plane does not.
pub fn not_ported(class: &str, owner: &str, what: &str) -> Error {
    Error::Unsupported(format!(
        "plane {class}: {what} is not ported yet (data/datasets/{owner} serves it); see the port \
         table in native/README.md."
    ))
}

impl Planned {
    /// The first option of `self.options` (in its order) that `options` gives, refused by name.
    fn refuse(&self, options: &[(String, Meta)]) -> Result<()> {
        for (name, what) in self.options {
            let Some((_, v)) = options.iter().find(|(n, _)| n == name) else {
                continue;
            };
            let value = scalar_repr(v).unwrap_or_else(|| format!("{v:?}"));
            return Err(not_ported(
                self.class,
                self.owner,
                &what.replace("{value}", &value),
            ));
        }
        Ok(())
    }
}

type Build = fn(&Options<'_>) -> Result<Box<dyn Family>>;

fn build<F: Family + 'static>(o: &Options<'_>) -> Result<Box<dyn Family>> {
    Ok(Box::new(F::parse(o)?))
}

const NOTHING_PLANNED: Option<&Planned> = None;

/// One row per family: its name, constructor, what it plans, and every option it reads (a
/// family's `parse` may read no other; `Options` refuses it). The option lists are the one owner
/// of the names a shell may pass; `plane_table()` serves them.
const REGISTRY: &[(&str, Build, Option<&Planned>, &[Decl])] = &[
    (
        "flow_synthetic",
        build::<super::flow::Flow>,
        NOTHING_PLANNED,
        &[
            ("grid", true),
            ("voxel_size_mm", true),
            ("frames", true),
            ("coils", true),
            ("vessels", true),
            ("peak_velocity", true),
            ("background_order", true),
            ("background_amplitude", true),
            ("noise_std", true),
            ("acceleration", true),
            ("center_fraction", true),
            ("sampling_pattern", true),
            ("sampling_sigma", true),
            ("venc", true),
            ("encoding_scheme", true),
            ("split", true),
        ],
    ),
    (
        "pde_burgers",
        build::<super::burgers::Burgers>,
        NOTHING_PLANNED,
        &[
            ("resolution", true),
            ("length_scale", true),
            ("smoothness", true),
            ("seed_offset", true),
            ("nu", true),
            ("final_time", true),
            ("n_steps", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "pde_darcy",
        build::<super::darcy::Darcy>,
        NOTHING_PLANNED,
        &[
            ("resolution", true),
            ("length_scale", true),
            ("smoothness", true),
            ("seed_offset", true),
            ("f_const", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "universal_fastmri_h5",
        build::<super::kspace_h5::Universal>,
        Some(&super::planned::UNIVERSAL),
        &[
            ("coil_processing_mode", true),
            ("rss_volume_pairing", true),
            ("coil_combine", false),
            ("coil_domain", false),
            ("coil_channels", false),
            ("coil_maps", false),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "universal_nifti",
        build::<super::nifti_volume::UniversalNifti>,
        Some(&super::planned::UNIVERSAL_NIFTI),
        &[("precision", true), ("compute", true)],
    ),
    (
        "bids_paired",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::BIDS_PAIRED),
        &[("precision", true), ("compute", true)],
    ),
    (
        "field_ref",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::FIELD_REF),
        &[("precision", true), ("compute", true)],
    ),
    (
        "oracle_bssfp",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::ORACLE_BSSFP),
        &[("precision", true), ("compute", true)],
    ),
    (
        "contrast_aware_paired",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::CONTRAST_AWARE_PAIRED),
        &[
            ("skip_nan_samples", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "fmri_bold_series",
        build::<super::nifti_volume::NiftiImages>,
        Some(&super::planned::FMRI_BOLD_SERIES),
        &[("precision", true), ("compute", true)],
    ),
    (
        "m4raw_repetition",
        build::<super::m4raw::M4Raw>,
        Some(&super::planned::M4RAW),
        &[
            ("substitute_unreadable_groups", false),
            ("use_repetitions", true),
            ("target_mode", true),
            ("nex_target_exclude_input", true),
            ("nex_fallback", true),
            ("coil_processing_mode", true),
            ("emit_alternate_input", true),
            ("emit_heldout_repetitions", true),
            ("emit_target_alt", true),
            ("repetition_stack", true),
            ("nex_registration", false),
            ("nex_shifts", false),
            ("coil_maps", false),
            ("phase_encode_axis", false),
            ("input_repetition", false),
            ("pair_seed", false),
            ("source_layout", false),
            ("stacked_combine", false),
            ("r2r_alpha", false),
            ("r2r_split_angle_deg", false),
            ("input_measured", false),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "m4raw_triplet",
        build::<super::m4raw_triplet::Triplet>,
        NOTHING_PLANNED,
        &[
            ("views", true),
            ("contrast_ids", false),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "m4raw_repetition_triplet",
        build::<super::m4raw_rep_triplet::RepTriplet>,
        NOTHING_PLANNED,
        &[("pairs", true), ("precision", true), ("compute", true)],
    ),
    (
        "slice_npy",
        build::<super::slice_npy::SliceNpy>,
        Some(&super::planned::SLICE),
        &[("precision", true), ("compute", true)],
    ),
    (
        "png_paired",
        build::<super::png_pair::PngPair>,
        NOTHING_PLANNED,
        &[("precision", true), ("compute", true)],
    ),
    (
        "bart_kspace",
        build::<super::bart::Bart>,
        Some(&super::planned::BART),
        &[
            ("role_dims", true),
            ("b1_nominal_flip_deg", false),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "synthetic",
        build::<super::synthetic::Synthetic>,
        NOTHING_PLANNED,
        &[("patch", true), ("precision", true), ("compute", true)],
    ),
    (
        "kspace_volume",
        build::<super::kspace_volume::KspaceVolume>,
        NOTHING_PLANNED,
        &[("precision", true), ("compute", true)],
    ),
    (
        "fmri_volume",
        build::<super::fmri_volume::FmriVolume>,
        Some(&super::planned::CORTICAL_SURFACE),
        &[
            ("target_shape", false),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "cine",
        build::<super::cine::Cine>,
        NOTHING_PLANNED,
        &[
            ("frame_axis", true),
            ("total_frames", true),
            ("target_source", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "unpaired_domain",
        build::<super::unpaired::Unpaired>,
        Some(&super::planned::UNPAIRED_DOMAIN),
        &[
            ("max_skip_attempts", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "quantitative",
        build::<super::quantitative::Quantitative>,
        NOTHING_PLANNED,
        &[
            ("target_maps", true),
            ("units", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "preprocessed",
        build::<super::preprocessed::Preprocessed>,
        NOTHING_PLANNED,
        &[
            ("kspace_roles", true),
            ("precision", true),
            ("compute", true),
        ],
    ),
    (
        "meta_eval_clean_refs",
        build::<super::clean_refs::CleanRefs>,
        Some(&super::planned::META_EVAL_CLEAN_REFS),
        &[],
    ),
];

/// The family names, in the registry's order.
pub fn names() -> Vec<&'static str> {
    REGISTRY.iter().map(|(n, _, _, _)| *n).collect()
}

/// The options `name` reads, each with whether it is required.
pub fn declared(name: &str) -> Result<&'static [Decl]> {
    Ok(row(name)?.3)
}

type Row = (
    &'static str,
    Build,
    Option<&'static Planned>,
    &'static [Decl],
);

fn row(name: &str) -> Result<&'static Row> {
    REGISTRY
        .iter()
        .find(|(n, _, _, _)| *n == name)
        .ok_or_else(|| {
            let known: Vec<&str> = REGISTRY.iter().map(|(n, _, _, _)| *n).collect();
            Error::Value(format!("unknown dataset family {name:?}; known: {known:?}"))
        })
}

/// The family `name` built from `options`, every option read or refused. A planned option is
/// refused before any other option is read, as the owners' shells refused it first.
pub fn parse(name: &str, options: &[(String, Meta)]) -> Result<Box<dyn Family>> {
    let (_, make, planned, decl) = row(name)?;
    if let Some(p) = planned {
        p.refuse(options)?;
    }
    let o = Options::new(name, options, decl);
    let family = make(&o)?;
    o.finish()?;
    Ok(family)
}

/// Refuses `options`, which a shell passes only when its owner serves them and the family does
/// not: the first planned one raises `Unsupported`; a name the family does not plan raises.
pub fn refuse(name: &str, options: &[(String, Meta)]) -> Result<()> {
    let (_, _, planned, _) = row(name)?;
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
