//! Per family, the options its Python owner serves and the family does not yet, in the order the
//! shells check them (`family::Planned`). Porting an option removes its row here.

use super::family::Planned;

/// `UniversalMRIDataset` (`universal_fastmri_h5`).
pub const UNIVERSAL: Planned = Planned {
    class: "UniversalMRIDataset",
    owner: "universal_dataset.py",
    options: &[
        ("io_strategy", "io_strategy={value}"),
        ("paired_io_strategy", "paired_io_strategy={value}"),
        ("image_domain_crop_or_pad", "image_domain_crop_or_pad"),
        ("coil_maps_missing", "coil_map_source with missing={value}"),
        (
            "sensitivity_path",
            "loading sensitivity_path (the owner drops it silently)",
        ),
    ],
};

/// `UniversalMRIDataset` on `nifti` (`universal_nifti`): what `_create_nifti_universal` never
/// passes, and a file of the other route's format (raised by the family's build check).
pub const UNIVERSAL_NIFTI: Planned = Planned {
    class: "UniversalMRIDataset",
    owner: "universal_dataset.py",
    options: &[
        (
            "paired_io_strategy",
            "paired_io_strategy={value} under io_strategy='nifti'",
        ),
        (
            "coil_processing_mode",
            "coil_processing_mode={value} under io_strategy='nifti'",
        ),
        ("coil_plan", "a coil_plan under io_strategy='nifti'"),
        ("coil_maps", "coil_map_source under io_strategy='nifti'"),
        (
            "sensitivity_path",
            "loading sensitivity_path under io_strategy='nifti'",
        ),
        (
            "file_format",
            "a {value} file under dataset_type='dicom', which the reader facade reads as \
             neither DICOM nor NIfTI",
        ),
        (
            "dicom_files",
            "the file {value} under dataset_type='nifti', which reads only .nii and .nii.gz \
             (dataset_type 'dicom' reads DICOM files and series)",
        ),
        (
            "nifti_files",
            "the NIfTI file {value} under dataset_type='dicom' (dataset_type 'nifti' reads it)",
        ),
    ],
};

/// `BidsPairedDataset` (`bids_paired`): the owner's `NiftiStrategy` reads other formats too.
pub const BIDS_PAIRED: Planned = Planned {
    class: "BidsPairedDataset",
    owner: "bids_paired_dataset.py",
    options: &[(
        "file_format",
        "a {value} file (only .nii and .nii.gz are read)",
    )],
};

/// `FieldRefDataset` (`field_ref`): as `BIDS_PAIRED`.
pub const FIELD_REF: Planned = Planned {
    class: "FieldRefDataset",
    owner: "field_ref_dataset.py",
    options: &[(
        "file_format",
        "a {value} file (only .nii and .nii.gz are read)",
    )],
};

/// `M4RawRepetitionDataset` (`m4raw_repetition`).
pub const M4RAW: Planned = Planned {
    class: "M4RawRepetitionDataset",
    owner: "m4raw_dataset.py",
    options: &[
        (
            "cross_contrast_unread",
            "the cross-contrast route with {value} (the owner reads it nowhere there)",
        ),
        (
            "nullspace_maps_estimate",
            "target_mode={value} without coil_maps_root (the owner runs ESPIRiT per item)",
        ),
        (
            "coil_maps_missing",
            "coil_maps_missing={value} (ESPIRiT runs per item in the owner)",
        ),
        (
            "nex_shifts_missing",
            "nex_shifts_missing={value} with a shift store (the owner estimates the groups the store \
             misses, per worker)",
        ),
        (
            "noise_covariance_fit",
            "noise_covariance={value} without noise_covariance_root (the owner fits it per \
             worker)",
        ),
        (
            "snapshot_records",
            "the loader's snapshot records (m4raw_repetitions and the two after it)",
        ),
    ],
};

/// `SliceDataset` (`slice_npy`): the owner reads any `load_tensor_from_file` format.
pub const SLICE: Planned = Planned {
    class: "SliceDataset",
    owner: "slice_dataset.py",
    options: &[("file_format", "a {value} slice file (only .npy is read)")],
};

/// `OracleBssfpDataset` (`oracle_bssfp`): the owner's `NiftiStrategy` reads other formats too.
pub const ORACLE_BSSFP: Planned = Planned {
    class: "OracleBssfpDataset",
    owner: "oracle_bssfp_dataset.py",
    options: &[(
        "file_format",
        "a {value} file (only .nii and .nii.gz are read)",
    )],
};

/// `FMRIBoldSeriesDataset` (`fmri_bold_series`): a format other than NIfTI or `.npy` is read by
/// the owner through nibabel's float64 `get_fdata`, which the plane does not serve.
pub const FMRI_BOLD_SERIES: Planned = Planned {
    class: "FMRIBoldSeriesDataset",
    owner: "fmri_bold_series_dataset.py",
    options: &[(
        "file_format",
        "a {value} volume (only .nii, .nii.gz and .npy are read; the owner's nibabel float64 \
         get_fdata path is not served)",
    )],
};

/// `ContrastAwarePairedDataset` (`contrast_aware_paired`): the plane reads the `nifti` loader only.
pub const CONTRAST_AWARE_PAIRED: Planned = Planned {
    class: "ContrastAwarePairedDataset",
    owner: "contrast_aware.py",
    options: &[
        (
            "io_strategy",
            "io_strategy={value} (the plane serves 'nifti' only)",
        ),
        (
            "file_format",
            "a {value} file (only .nii and .nii.gz are read)",
        ),
    ],
};

/// `BartKspaceDataset` (`bart_kspace`): the non-Cartesian recon is a NUFFT adjoint (golden-angle
/// trajectory, density compensation), and the library has no non-uniform FFT.
pub const BART: Planned = Planned {
    class: "BartKspaceDataset",
    owner: "bart_dataset.py",
    options: &[(
        "sampling",
        "sampling={value} (its recon is a non-uniform FFT adjoint, which the plane lacks)",
    )],
};

/// `UnpairedDomainDataset` (`unpaired_domain`): the plane reads the `nifti` loader only.
pub const UNPAIRED_DOMAIN: Planned = Planned {
    class: "UnpairedDomainDataset",
    owner: "unpaired_domain_pair.py",
    options: &[
        (
            "io_strategy",
            "io_strategy={value} (the plane serves 'nifti' only)",
        ),
        (
            "file_format",
            "a {value} file (only .nii and .nii.gz are read)",
        ),
    ],
};

/// `CorticalSurfaceDataset` (`fmri_volume` with a `grid` link): grid companions without a reader.
pub const CORTICAL_SURFACE: Planned = Planned {
    class: "CorticalSurfaceDataset",
    owner: "cortical_surface_dataset.py",
    options: &[(
        "grid_format",
        "a {value} grid companion (only .npy is read; GIFTI, CIFTI and FreeSurfer morph files \
         have no Rust reader)",
    )],
};

/// `MetaEvalCleanRefsDataset` (`meta_eval_clean_refs`): a caller's own loader is Python code.
pub const META_EVAL_CLEAN_REFS: Planned = Planned {
    class: "MetaEvalCleanRefsDataset",
    owner: "meta_eval_clean_refs.py",
    options: &[(
        "loader",
        "loader={value} (the plane reads the .pt file itself, as safe_torch_load does)",
    )],
};
