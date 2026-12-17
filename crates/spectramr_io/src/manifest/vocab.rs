//! The closed vocabularies of the manifest. A value outside one raises with the list.

pub struct Vocab {
    pub name: &'static str,
    pub items: &'static [&'static str],
}

pub const STANDARDS: Vocab = Vocab {
    name: "standard",
    items: &[
        "ismrmrd",
        "bids",
        "dicom",
        "nifti",
        "h5",
        "bart_cfl",
        "mat",
        "npy",
        "pt",
        "png",
        "twix",
        "paired",
        "nrrd",
        "gipl",
        "pulseq_seq",
    ],
};
pub const DATA_KINDS: Vocab = Vocab {
    name: "data_kind",
    items: &[
        "kspace",
        "image",
        "complex_image",
        "magnitude_image",
        "sensitivity_maps",
        "bssfp",
        "mrf",
        "qmaps",
        "fmri",
        "diffusion",
        "qsm",
        "cine",
        "radial",
        "spiral",
        "cartesian",
        "phantom",
        "ultra_low_field",
        "multi_echo",
        "multi_coil",
        "real_time",
        "4d_flow",
    ],
};
pub const REPRESENTATION: Vocab = Vocab {
    name: "representation",
    items: &["kspace", "image", "both"],
};
pub const DIMENSIONALITY: Vocab = Vocab {
    name: "dimensionality",
    items: &["2d", "3d", "4d"],
};
pub const TRAJECTORY: Vocab = Vocab {
    name: "trajectory",
    items: &["cartesian", "radial", "spiral", "other"],
};
pub const ROLE: Vocab = Vocab {
    name: "contrast role",
    items: &["input", "target", "both", "auxiliary"],
};
pub const PAIRING: Vocab = Vocab {
    name: "pairing kind",
    items: &["none", "input_target", "multi_repetition", "multi_contrast"],
};
pub const CONTAINER: Vocab = Vocab {
    name: "container",
    items: &["per_file", "per_volume", "per_slice", "per_repetition"],
};
pub const COMPLEX_LAYOUT: Vocab = Vocab {
    name: "complex_layout",
    items: &["interleaved", "split", "native_complex", "none"],
};
pub const BYTE_ORDER: Vocab = Vocab {
    name: "byte_order",
    items: &["little", "big"],
};
pub const IDENTITY: Vocab = Vocab {
    name: "identity column",
    items: &["subject_id", "session", "site", "path"],
};

impl Vocab {
    pub fn check(&self, value: &str, path: &str) -> super::super::core::error::Result<()> {
        if self.items.contains(&value) {
            return Ok(());
        }
        super::strict::bad(
            path,
            format!(
                "unknown {} {value:?}; expected one of [{}]",
                self.name,
                self.items.join(", ")
            ),
        )
    }
}
