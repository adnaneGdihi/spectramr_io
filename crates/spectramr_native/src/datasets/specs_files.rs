//! The options of the sources that read files: k-space and NIfTI volumes, images, preprocessed
//! stores. Each `Spec` names every option its family's `parse` may read; `Ty::Any` marks a value
//! `Args` has no type for (lists of numbers, floats), which `Options` checks at the read.

use super::super::sample::args::{Opt, Spec, Ty};
use super::heads::{Fixed, Head};
use super::options::{COMPUTE, MAYBE_INT, PRECISION, opt, req};

/// fastMRI's coil processing: `CoilCombineTransform` at its head mount (data-layer ruling,
/// section 6), at the dataset's precision plan, on k-space unless the item holds `image`; the
/// mode, its axes and the RSS pairing arrive per arm as `head.CoilCombineTransform.*`.
pub const UNIVERSAL_FASTMRI_H5_HEAD: &[Head] = &[Head {
    stage: "CoilCombineTransform",
    options: &[("precision_mode", "precision"), ("compute", "compute")],
    fixed: &[
        (
            "keys",
            Fixed::Texts(&["kspace", "image", "input", "target"]),
        ),
        ("served", Fixed::Text("by_image_key")),
        ("image_key", Fixed::Text("image")),
        ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
        ("mount", Fixed::Text("head")),
        ("precision", Fixed::Text("plan")),
    ],
    per_arm: &["method", "combine", "domain", "channels", "pairing"],
    member: None,
}];

pub const UNIVERSAL_FASTMRI_H5: Spec = Spec {
    name: "universal_fastmri_h5",
    options: &[
        opt("coil_maps", Ty::Bool),
        opt("domain_mix", Ty::Text),
        PRECISION,
        COMPUTE,
    ],
};

/// `volume`: `layout` picks the item a member serves (`kinds::VOLUME`).
pub const VOLUME_OPTIONS: &[Opt] = &[
    req("layout", Ty::Text),
    opt("skip_nan_samples", Ty::Bool),
    PRECISION,
    COMPUTE,
];

pub const VOLUME: Spec = Spec {
    name: "volume",
    options: VOLUME_OPTIONS,
};

pub const DICOM_SERIES: Spec = Spec {
    name: "dicom_series",
    options: &[PRECISION, COMPUTE],
};

pub const SLICE_NPY: Spec = Spec {
    name: "slice_npy",
    options: &[PRECISION, COMPUTE],
};

pub const PNG_PAIRED: Spec = Spec {
    name: "png_paired",
    options: &[PRECISION, COMPUTE],
};

pub const FMRI_VOLUME: Spec = Spec {
    name: "fmri_volume",
    options: &[opt("target_shape", Ty::Any), PRECISION, COMPUTE],
};

pub const CINE: Spec = Spec {
    name: "cine",
    options: &[
        req("frame_axis", Ty::Int),
        req("total_frames", MAYBE_INT),
        req("target_source", Ty::Text),
        PRECISION,
        COMPUTE,
    ],
};

/// The field `bart_kspace` stamps for `DoubleAngleB1`: `[flip count, flip channel stride]`.
pub const BART_FLIP_LAYOUT: &str = "bart_flip_layout";

/// `BartKspaceDataset`'s Cartesian recon: the coil stage's raw image-domain RSS of the k-space
/// `input` `(coil, H, W, L)` (kept uncast, so the B1 map reads the recon's precision), the `L`
/// leading roles moved to channels, then the double-angle B1 map from flips 0 and 1.
pub const BART_KSPACE_HEAD: &[Head] = &[
    Head {
        stage: "CoilCombineTransform",
        options: &[("precision_mode", "precision"), ("compute", "compute")],
        fixed: &[
            ("keys", Fixed::Texts(&["input"])),
            ("served", Fixed::Text("kspace")),
            ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
            ("mount", Fixed::Text("head")),
            ("precision", Fixed::Text("plan")),
            ("method", Fixed::Text("composable")),
            ("combine", Fixed::Text("rss")),
            ("domain", Fixed::Text("image")),
            ("channels", Fixed::Text("complex")),
            ("pairing", Fixed::Text("slice_interleave")),
        ],
        per_arm: &[],
        member: None,
    },
    Head {
        stage: "SlabToChannel",
        options: &[],
        fixed: &[
            ("include", Fixed::Texts(&["input"])),
            ("flatten_when", Fixed::Text("depth_above_one")),
        ],
        per_arm: &[],
        member: None,
    },
    Head {
        stage: "DoubleAngleB1",
        options: &[("flip_deg", "b1_nominal_flip_deg")],
        fixed: &[
            ("key", Fixed::Text("input")),
            ("output", Fixed::Text("b1_map")),
            ("layout", Fixed::Text(BART_FLIP_LAYOUT)),
        ],
        per_arm: &[],
        member: None,
    },
];

pub const BART_KSPACE: Spec = Spec {
    name: "bart_kspace",
    options: &[
        req("role_dims", Ty::Any),
        opt("b1_nominal_flip_deg", Ty::Any),
        PRECISION,
        COMPUTE,
    ],
};

pub const BART_KSPACE_RADIAL: Spec = Spec {
    name: "bart_kspace_radial",
    options: &[req("role_dims", Ty::Any), PRECISION, COMPUTE],
};

/// `bart_kspace_radial`: the owner's `_noncartesian_recon` as heads, the geometry pinned as
/// `ISMRMRD_HEAD`'s; the golden-angle trajectory spans the readout (scale 1). The density
/// compensation and `delta_te` (None: no `b0_map`) arrive per arm.
pub const BART_KSPACE_RADIAL_HEAD: &[Head] = &[
    Head {
        stage: "NufftAdjointRecon",
        options: &[("precision_mode", "precision"), ("compute", "compute")],
        fixed: &[
            ("kspace_key", Fixed::Text("kspace")),
            ("kspace_layout", Fixed::Text("readout_major")),
            ("trajectory", Fixed::Text("golden_angle")),
            ("trajectory_scale", Fixed::Float(1.0)),
            ("keys", Fixed::Texts(&["input", "target"])),
            ("size_key", Fixed::Text("bart_im_size")),
            ("dcf_iterations", Fixed::Int(10)),
            ("grid_factor", Fixed::Int(2)),
            ("kernel_width", Fixed::Int(6)),
            ("kbwidth", Fixed::Float(2.34)),
        ],
        per_arm: &["density_compensation"],
        member: None,
    },
    Head {
        stage: "B0FromEcho",
        options: &[("precision_mode", "precision"), ("compute", "compute")],
        fixed: &[
            ("image_key", Fixed::Text("input")),
            ("out_key", Fixed::Text("b0_map")),
            ("layout_key", Fixed::Text("bart_layout")),
        ],
        per_arm: &["delta_te"],
        member: None,
    },
    Head {
        stage: "CoilCombineTransform",
        options: &[("precision_mode", "precision"), ("compute", "compute")],
        fixed: &[
            ("keys", Fixed::Texts(&["input", "target"])),
            ("served", Fixed::Text("image")),
            ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
            ("mount", Fixed::Text("head")),
            ("precision", Fixed::Text("plan")),
            ("method", Fixed::Text("rss_image")),
            ("pairing", Fixed::Text("slice_interleave")),
            ("layout_key", Fixed::Text("bart_layout")),
        ],
        per_arm: &[],
        member: None,
    },
];

/// `ismrmrd`: the owner's recon as heads (data-layer ruling, section 8.2), the adjoint NUFFT per
/// coil then the coil stage's RSS, both at the dataset's precision plan; the density compensation
/// arrives per arm as `head.NufftAdjointRecon.density_compensation`. The image size and the
/// coordinate columns and scales come from the source per item (`ismrmrd_geometry`, which reads
/// `im_size` and `trajectory_scale`). The NUFFT geometry and the Pipe-Menon iterations are pinned
/// to `torchkbnufft`'s defaults (grid 2N, J = 6, kbwidth 2.34, 10 iterations; owner ruling
/// 2026-12-09).
pub const ISMRMRD_HEAD: &[Head] = &[
    Head {
        stage: "NufftAdjointRecon",
        options: &[("precision_mode", "precision"), ("compute", "compute")],
        fixed: &[
            ("kspace_key", Fixed::Text("kspace")),
            ("kspace_layout", Fixed::Text("acquisition_major")),
            ("trajectory", Fixed::Text("key")),
            ("trajectory_key", Fixed::Text("trajectory")),
            ("keys", Fixed::Texts(&["input", "target"])),
            ("size_key", Fixed::Text("ismrmrd_im_size")),
            ("axes_key", Fixed::Text("ismrmrd_k_axes")),
            ("dcf_iterations", Fixed::Int(10)),
            ("grid_factor", Fixed::Int(2)),
            ("kernel_width", Fixed::Int(6)),
            ("kbwidth", Fixed::Float(2.34)),
        ],
        per_arm: &["density_compensation"],
        member: None,
    },
    Head {
        stage: "CoilCombineTransform",
        options: &[("precision_mode", "precision"), ("compute", "compute")],
        fixed: &[
            ("keys", Fixed::Texts(&["input", "target"])),
            ("served", Fixed::Text("image")),
            ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
            ("mount", Fixed::Text("head")),
            ("precision", Fixed::Text("plan")),
            ("method", Fixed::Text("rss_image")),
            ("pairing", Fixed::Text("slice_interleave")),
        ],
        per_arm: &[],
        member: None,
    },
];

pub const ISMRMRD: Spec = Spec {
    name: "ismrmrd",
    options: &[
        req("include", Ty::Texts),
        opt("im_size", Ty::Any),
        req("trajectory_scale", Ty::Any),
        req("paired_trajectory", Ty::Bool),
        PRECISION,
        COMPUTE,
    ],
};

pub const UNPAIRED_DOMAIN: Spec = Spec {
    name: "unpaired_domain",
    options: &[req("max_skip_attempts", Ty::Int), PRECISION, COMPUTE],
};

pub const QUANTITATIVE: Spec = Spec {
    name: "quantitative",
    options: &[
        req("target_maps", Ty::Texts),
        req("units", Ty::Text),
        PRECISION,
        COMPUTE,
    ],
};

pub const PREPROCESSED: Spec = Spec {
    name: "preprocessed",
    options: &[req("kspace_roles", Ty::Texts), PRECISION, COMPUTE],
};

pub const META_EVAL_CLEAN_REFS: Spec = Spec {
    name: "meta_eval_clean_refs",
    options: &[],
};

/// `_center_fit`: `target_shape` is in the owner's `(T, H, W, D)` order, the item frames first.
pub const FMRI_VOLUME_HEAD: &[Head] = &[Head {
    stage: "CentredFit",
    options: &[("shape", "target_shape")],
    fixed: &[
        ("key", Fixed::Text("image")),
        ("order", Fixed::Ints(&[3, 0, 1, 2])),
    ],
    per_arm: &[],
    member: None,
}];

/// `load_grayscale_png`'s `/ 255` into the plan's float, on every role including the lesion map.
pub const PNG_PAIRED_HEAD: &[Head] = &[Head {
    stage: "FixedScale",
    options: &[("precision", "precision"), ("compute", "compute")],
    fixed: &[
        ("keys", Fixed::Texts(&["input", "target", "lesion"])),
        ("divisor", Fixed::Float(255.0)),
    ],
    per_arm: &[],
    member: None,
}];

/// The maps min-max scaled when `units` is `normalized`, then `target` as the maps concatenated.
pub const QUANTITATIVE_HEAD: &[Head] = &[
    Head {
        stage: "UnitRange",
        options: &[("keys", "target_maps"), ("units", "units")],
        fixed: &[],
        per_arm: &[],
        member: None,
    },
    Head {
        stage: "ConcatRole",
        options: &[("keys", "target_maps")],
        fixed: &[("into", Fixed::Text("target"))],
        per_arm: &[],
        member: None,
    },
];
