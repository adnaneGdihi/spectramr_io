//! The `volume` kind (step C9): one reader of whole files, its member picked by `layout`. Each
//! member lists the options it reads in its old source's order (so an old name lists them as its
//! source did) and requires those its old source required.
//!
//! - `universal`, `images`, `contrast`, `bssfp`, `series`: the six NIfTI owners (row 5's reader).
//! - `maps`: `QuantitativeMapDataset` (M9b); its head stages are member-scoped in `VOLUME_HEAD`.
//! - `frames`: `CineMRIDataset`; `fmri`: `FMRIVolumeDataset` and, with a grid link,
//!   `CorticalSurfaceDataset` (`CentredFit` is its member-scoped head); `unpaired`:
//!   `UnpairedDomainDataset` (M9b-2).

use super::kinds::{By, PC, Reads, build, member};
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
        member("universal", build::<UniversalNifti>, PC),
        member("images", build::<NiftiImages>, PC),
        member("contrast", build::<NiftiImages>, CONTRAST),
        member("bssfp", build::<NiftiImages>, PC),
        member("series", build::<NiftiImages>, PC),
        member("maps", build::<Quantitative>, MAPS),
        member("frames", build::<Cine>, FRAMES),
        member("fmri", build::<FmriVolume>, FMRI),
        member("unpaired", build::<Unpaired>, UNPAIRED),
    ],
};
