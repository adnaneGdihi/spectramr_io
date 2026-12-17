//! The dataset profiles: what no file says (origin, license, acquisition, roles) and how the
//! scanner reads the tree. One entry per dataset kind; a kind not listed is refused by name.

use super::super::core::error::{Error, Result};
use super::super::core::py_json::Value;
use super::defaults::V::{self, B, L, R, S, U};
use super::defaults::filled;
use super::schema::{DATASET, LAYOUT};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Naming {
    Fastmri,
    M4Raw,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scan {
    /// `*.h5`, one record per file, subject and contrast from the name.
    H5(Naming),
    /// BIDS-named NIfTI files: `sub-<id>[_ses-<s>][_run-<n>]_<contrast>.nii[.gz]`.
    Bids,
    /// `<subject>/<name>_<slice>.npy`, one record per slice.
    NpySlices,
    /// `<name>.cfl` with its `<name>.hdr`.
    Cfl,
    /// `*.nii[.gz]` straight under the root, the stem is the subject.
    FlatNifti,
}

pub struct Profile {
    pub key: &'static str,
    pub scan: Scan,
    dataset: &'static [(&'static str, V)],
    layout: &'static [(&'static str, V)],
}

impl Profile {
    pub fn dataset(&self) -> Result<Value> {
        filled(DATASET, self.dataset)
    }

    pub fn layout(&self) -> Result<Value> {
        filled(LAYOUT, self.layout)
    }
}

const FASTMRI: Profile = Profile {
    key: "fastmri_brain",
    scan: Scan::H5(Naming::Fastmri),
    dataset: &[
        ("name", S("fastMRI brain multi-coil")),
        ("kind", S("fastmri_brain")),
        ("source.origin", S("NYU fastMRI")),
        ("source.url", S("https://fastmri.med.nyu.edu/")),
        ("source.access_tier", S("application")),
        ("domain", S("brain")),
        ("standards", L(&["h5", "ismrmrd"])),
        ("data_kinds", L(&["kspace", "multi_coil", "cartesian"])),
        ("representation", S("kspace")),
        ("acquisition.dimensionality", S("2d")),
        ("acquisition.trajectory", S("cartesian")),
        (
            "acquisition.sequences",
            L(&["AXT1", "AXT1POST", "AXT2", "AXFLAIR"]),
        ),
        (
            "contrasts.names",
            L(&["AXT1", "AXT1POST", "AXT2", "AXFLAIR"]),
        ),
        ("pairing.kind", S("none")),
        ("requirements.readers", L(&["h5"])),
        ("splits.declared_hints", L(&["train", "val", "test"])),
        ("splits.native_split", B(true)),
    ],
    layout: &[
        ("container", S("per_volume")),
        (
            "path_template",
            S("{split_dir}/file_brain_{contrast}_{n}_{subject}.h5"),
        ),
        ("files.extension_set", L(&[".h5"])),
        ("array.dataset_key", S("kspace")),
        ("array.complex_layout", S("native_complex")),
        ("identity", L(&["subject_id", "path"])),
    ],
};

const M4RAW: Profile = Profile {
    key: "m4raw",
    scan: Scan::H5(Naming::M4Raw),
    dataset: &[
        ("name", S("M4Raw")),
        ("kind", S("m4raw")),
        ("source.origin", S("M4Raw multi-repetition low-field brain")),
        ("source.access_tier", S("open")),
        ("domain", S("brain")),
        ("standards", L(&["h5", "ismrmrd"])),
        (
            "data_kinds",
            L(&["kspace", "multi_coil", "cartesian", "ultra_low_field"]),
        ),
        ("representation", S("kspace")),
        ("acquisition.field_strength_t", V::NL(&[0.3])),
        ("acquisition.dimensionality", S("2d")),
        ("acquisition.n_coils", U(4)),
        ("acquisition.trajectory", S("cartesian")),
        ("contrasts.names", L(&["T1", "T2", "FLAIR", "GRE"])),
        ("pairing.kind", S("multi_repetition")),
        ("requirements.readers", L(&["h5"])),
        ("splits.declared_hints", L(&["train", "val", "test"])),
        ("splits.native_split", B(true)),
    ],
    layout: &[
        ("container", S("per_repetition")),
        (
            "path_template",
            S("{split_dir}/{subject}_{contrast}{repetition}.h5"),
        ),
        ("files.extension_set", L(&[".h5"])),
        ("array.dataset_key", S("kspace")),
        ("identity", L(&["subject_id", "path"])),
    ],
};

const ULF_PAIRED: Profile = Profile {
    key: "ulf_paired",
    scan: Scan::Bids,
    dataset: &[
        (
            "name",
            S("Paired 64 mT and 3 T brain MRI, healthy subjects"),
        ),
        ("kind", S("ulf_paired")),
        ("domain", S("brain")),
        ("standards", L(&["bids", "nifti", "paired"])),
        ("data_kinds", L(&["image", "ultra_low_field"])),
        ("representation", S("image")),
        ("acquisition.field_strength_t", V::NL(&[0.064, 3.0])),
        ("acquisition.dimensionality", S("3d")),
        (
            "contrasts.names",
            L(&["T1w_ulf", "T2w_ulf", "FLAIR_ulf", "ADC_ulf"]),
        ),
        (
            "contrasts.roles",
            R(&[
                ("T1w_ulf", "input"),
                ("T2w_ulf", "input"),
                ("FLAIR_ulf", "input"),
                ("ADC_ulf", "input"),
            ]),
        ),
        ("pairing.kind", S("input_target")),
        ("requirements.readers", L(&["nifti"])),
        ("requirements.needs_extraction", B(true)),
        ("splits.native_split", B(false)),
    ],
    layout: &[
        ("container", S("per_volume")),
        (
            "path_template",
            S("{subject}/{subject}_{session}_{run}_{contrast}.nii.gz"),
        ),
        ("files.extension_set", L(&[".nii.gz"])),
        ("identity", L(&["subject_id", "session"])),
    ],
};

/// Layout-only profiles for trees no dataset kind names yet; their metadata stays unknown.
const NPY_SLICES: Profile = Profile {
    key: "npy_slices",
    scan: Scan::NpySlices,
    dataset: &[
        ("name", S("npy slices")),
        ("kind", S("npy_slices")),
        ("standards", L(&["npy"])),
        ("pairing.kind", S("none")),
        ("representation", S("image")),
    ],
    layout: &[
        ("container", S("per_slice")),
        ("path_template", S("{subject}/{name}_{slice}.npy")),
        ("files.extension_set", L(&[".npy"])),
        ("identity", L(&["subject_id"])),
    ],
};
const BART_CFL: Profile = Profile {
    key: "bart_cfl",
    scan: Scan::Cfl,
    dataset: &[
        ("name", S("BART cfl")),
        ("kind", S("bart_cfl")),
        ("standards", L(&["bart_cfl"])),
        ("pairing.kind", S("none")),
        ("representation", S("kspace")),
    ],
    layout: &[
        ("container", S("per_file")),
        ("path_template", S("{subject}.cfl")),
        ("files.extension_set", L(&[".cfl", ".hdr"])),
        ("array.complex_layout", S("interleaved")),
        ("identity", L(&["subject_id"])),
    ],
};
const FLAT_NIFTI: Profile = Profile {
    key: "flat_nifti",
    scan: Scan::FlatNifti,
    dataset: &[
        ("name", S("flat NIfTI")),
        ("kind", S("flat_nifti")),
        ("standards", L(&["nifti"])),
        ("pairing.kind", S("none")),
        ("representation", S("image")),
    ],
    layout: &[
        ("container", S("per_volume")),
        ("path_template", S("{subject}.nii.gz")),
        ("files.extension_set", L(&[".nii", ".nii.gz"])),
        ("identity", L(&["subject_id"])),
    ],
};

const TABLE: [&Profile; 6] = [
    &FASTMRI,
    &M4RAW,
    &ULF_PAIRED,
    &NPY_SLICES,
    &BART_CFL,
    &FLAT_NIFTI,
];

pub fn keys() -> Vec<&'static str> {
    TABLE.iter().map(|p| p.key).collect()
}

pub fn profile(key: &str) -> Result<&'static Profile> {
    TABLE.iter().find(|p| p.key == key).copied().ok_or_else(|| {
        Error::Value(format!(
            "no dataset profile {key:?}; known profiles: [{}]. A dataset kind needs an entry in \
             manifest/profile.rs before its tree can be indexed",
            keys().join(", ")
        ))
    })
}
