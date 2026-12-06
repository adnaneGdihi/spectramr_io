//! The digital twin's kwargs on the plane (`twin.rs`): those a stage reads, those a one-slice,
//! marker-free twin never reads, those taken only at one value, and those the source owns.

use super::super::core::error::{Error, Result};
use super::Opt;

/// The twin kwargs a stage reads, with `DigitalTwinConfig`'s default (a test reads them live).
pub(super) const LEVELS: [(&str, f64); 18] = [
    ("motion_severity", 1.0),
    ("max_translation_mm", 5.0),
    ("max_rotation", 0.05),
    ("b0_strength", 0.3),
    ("acceleration", 4.0),
    ("gibbs_truncation", 0.85),
    ("chemical_shift_hz", 1171.875),
    ("eddy_strength", 0.1),
    ("spike_probability", 0.01),
    ("b0_dwell_time", 1e-5),
    ("gradient_nonlinearity_severity", 2e-6),
    ("magic_angle_te", 20.0),
    ("magic_angle_t2_base", 10.0),
    ("magic_angle_t2_magic", 30.0),
    ("magic_angle_collagen_fraction", 0.05),
    ("center_fraction", 0.08),
    ("b1_strength", 0.2),
    ("crosstalk_fraction", 0.05),
];

/// Kwargs a one-slice, marker-free twin never reads (accepted, as the owner accepts them).
const INERT: [&str; 6] = [
    "motion_amplitude_mm",
    "motion_frequency",
    "elastic_modes",
    "degradation_schedule_power",
    "per_channel_marker_prior",
    "coherent_3d_motion",
];

/// Kwargs taken only at the value the stages assume: `(name, value)`.
const FIXED: [(&str, &str); 6] = [
    ("motion_type", "'rigid'"),
    ("motion_composite", "None"),
    ("noise_covariance", "'white'"),
    ("voxel_spacing_source", "'header'"),
    ("voxel_spacing_mm", "None"),
    ("marker_is_water_only", "False"),
];

/// Kwargs the source owns (`sim2rank_twin_source._OWNED`).
const OWNED: [&str; 10] = [
    "im_size",
    "marker_type",
    "progressive_degradations",
    "degradation_ranges",
    "degradation_schedule",
    "degradation_schedules",
    "severity_axes",
    "mask_axis",
    "phase_encode_axis",
    "scanner_profile",
];

/// Every kwarg name `check_opts` accepts.
pub(super) fn known(name: &str) -> bool {
    LEVELS.iter().any(|(k, _)| *k == name)
        || INERT.contains(&name)
        || FIXED.iter().any(|(k, _)| *k == name)
        || name == "magic_angle_tissue_class"
}

/// The owner's checks on `axis_kwargs`, then the native refusals, each by name.
pub(super) fn check_opts(axis: &str, opts: &[(String, Opt)]) -> Result<()> {
    let owned: Vec<&str> = opts
        .iter()
        .map(|(k, _)| k.as_str())
        .filter(|k| OWNED.contains(k) || k.starts_with("enable_") || *k == "arm_name")
        .collect();
    if !owned.is_empty() {
        return Err(Error::Value(format!(
            "axis_kwargs may not set {owned:?}; the twin_native source owns them."
        )));
    }
    for (k, v) in opts {
        if let Some((_, want)) = FIXED.iter().find(|(n, _)| n == k) {
            if v.py_repr() != *want {
                return Err(Error::Value(format!(
                    "twin_native axis {axis:?}: {k}={} is not ported natively (only {want})",
                    v.py_repr()
                )));
            }
        } else if !known(k) {
            return Err(Error::Type(format!(
                "twin_native axis {axis:?} rejects axis_kwargs: unexpected keyword argument {k:?}"
            )));
        }
    }
    Ok(())
}
