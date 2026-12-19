//! The `volume` kind (step C9): one reader of whole files, its member picked by `layout`. Each
//! member lists the options it reads in its old source's order (so an old name lists them as its
//! source did) and requires those its old source required.
//!
//! - `universal`, `images`, `contrast`, `bssfp`, `series`: the six NIfTI owners (row 5's reader).
//! - `maps`: `QuantitativeMapDataset` (M9b); its head stages are member-scoped in `VOLUME_HEAD`.
//! - `frames`: `CineMRIDataset`; `fmri`: `FMRIVolumeDataset` and, with a grid link,
//!   `CorticalSurfaceDataset` (`CentredFit` is its member-scoped head); `unpaired`:
//!   `UnpairedDomainDataset` (M9b-2).

use super::kinds::{By, PC, Reads, build, member, planned};
use super::planned as p;
use super::{
    cine::Cine, fmri_volume::FmriVolume, nifti_volume::NiftiImages, quantitative::Quantitative,
    universal_image::UniversalNifti, unpaired::Unpaired,
};

const CONTRAST: Reads = &[
    ("skip_nan_samples", true),
    ("precision", true),
    ("compute", true),
];
const MAPS: Reads = &[
    ("target_maps", true),
    ("units", true),
    ("precision", true),
    ("compute", true),
];
const FRAMES: Reads = &[
    ("frame_axis", true),
    ("total_frames", true),
    ("target_source", true),
    ("precision", true),
    ("compute", true),
];
const FMRI: Reads = &[
    ("target_shape", false),
    ("precision", true),
    ("compute", true),
];
const UNPAIRED: Reads = &[
    ("max_skip_attempts", true),
    ("precision", true),
    ("compute", true),
];

pub static VOLUME: By = By {
    option: "layout",
    members: &[
        planned(
            member("universal", build::<UniversalNifti>, PC),
            &p::UNIVERSAL_NIFTI,
        ),
        planned(member("images", build::<NiftiImages>, PC), &p::NIFTI_IMAGES),
        planned(
            member("contrast", build::<NiftiImages>, CONTRAST),
            &p::CONTRAST_AWARE_PAIRED,
        ),
        planned(member("bssfp", build::<NiftiImages>, PC), &p::ORACLE_BSSFP),
        planned(
            member("series", build::<NiftiImages>, PC),
            &p::FMRI_BOLD_SERIES,
        ),
        member("maps", build::<Quantitative>, MAPS),
        member("frames", build::<Cine>, FRAMES),
        planned(
            member("fmri", build::<FmriVolume>, FMRI),
            &p::CORTICAL_SURFACE,
        ),
        planned(
            member("unpaired", build::<Unpaired>, UNPAIRED),
            &p::UNPAIRED_DOMAIN,
        ),
    ],
};
