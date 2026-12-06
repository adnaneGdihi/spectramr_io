//! The option names each project shell's constructor check accepts (`plane_project_check`), one
//! row per kind; the check and `plane_table()` both read this table.

#[rustfmt::skip]
pub const OPTIONS: [(&str, &[&str]); 11] = [
    ("AcquiredMeasurement", &["phase_encode_axis"]),
    ("CoilCombineTransform", &["method", "keys", "sensitivity_key", "channel_groups"]),
    ("CoilDropout", &["probability", "min_coils"]),
    ("CoilSubset", &["keep", "reference"]),
    ("CoilWhitening", &["source", "dataset_type", "m4raw"]),
    ("ComplementaryRepMasking", &["acceleration", "center_fraction", "mode"]),
    ("NoiseGateTransform", &["keys", "threshold_percentile", "mask_value"]),
    ("PhysicsSynchronization", &["source_key", "kspace_key", "fft_norm"]),
    ("RetrospectiveImageUndersampling", &["acceleration", "center_fraction", "mask_type", "image_key", "target_key"]),
    ("SVDCoilCompressionOnInput", &["num_virtual_coils", "calibration_lines", "basis_solver"]),
    ("ScoutAcquisitionTransform", &["scout_resolution", "domain"]),
];

/// The options `kind`'s check accepts; None for a kind with no declared check.
pub fn options(kind: &str) -> Option<&'static [&'static str]> {
    OPTIONS.iter().find(|(k, _)| *k == kind).map(|(_, o)| *o)
}
