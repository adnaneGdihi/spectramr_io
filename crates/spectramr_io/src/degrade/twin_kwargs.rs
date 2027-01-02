//! The digital twin's kwargs on the plane (`twin.rs`): those a stage reads, those a one-slice,
//! marker-free twin never reads, those taken only at one value, and those the source owns.

use super::super::core::error::{Error, Result};
use super::super::core::meta::Meta;
use super::super::sample::args::{Opt as Declared, Spec};
use super::interference::AMPLITUDE;
use super::op_read::retired_repr;
use super::twin::{B1_ALPHA, CLEAN_DB, SNR_DB, TISSUE_CLASS};
use super::twin_levels::EXTRAS;
use super::{chemical, geowarp};

/// The twin kwargs a stage reads, with `DigitalTwinConfig`'s default (a test reads them live).
pub(super) const LEVELS: [(&str, f64); 20] = [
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
    ("rf_zipper_location", 0.75),
    ("rf_zipper_intensity", 0.15),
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

/// The kwargs no stage reads: accepted by name, their values checked by [`check_opts`].
pub(super) fn unread() -> impl Iterator<Item = &'static str> {
    INERT.into_iter().chain(FIXED.iter().map(|(k, _)| *k))
}

const N_DECLARED: usize = LEVELS.len() + EXTRAS.len() + INERT.len() + FIXED.len() + 1;

/// Every name a twin call or plan may carry, for the one reader (`twin_levels::Levels`).
const DECLARED: [Declared; N_DECLARED] = {
    let mut out = [Declared::any(""); N_DECLARED];
    let mut n = 0;
    let mut i = 0;
    while i < LEVELS.len() {
        out[n] = Declared::any(LEVELS[i].0);
        n += 1;
        i += 1;
    }
    i = 0;
    while i < EXTRAS.len() {
        out[n] = Declared::any(EXTRAS[i]);
        n += 1;
        i += 1;
    }
    i = 0;
    while i < INERT.len() {
        out[n] = Declared::any(INERT[i]);
        n += 1;
        i += 1;
    }
    i = 0;
    while i < FIXED.len() {
        out[n] = Declared::any(FIXED[i].0);
        n += 1;
        i += 1;
    }
    out[n] = Declared::any("magic_angle_tissue_class");
    out
};

/// The twin's levels as the one reader binds them.
pub(crate) const SPEC: Spec = Spec {
    name: "twin_native",
    options: &DECLARED,
};

/// Whether [`SPEC`], the one list of the twin's names, declares `name`.
pub(super) fn declared(name: &str) -> bool {
    SPEC.options.iter().any(|o| o.name == name)
}

/// Every kwarg name `check_opts` accepts: a name of [`SPEC`] other than the plan-only ones.
fn known(name: &str) -> bool {
    declared(name) && !EXTRAS.contains(&name)
}

/// The options a twin axis acts on: every accepted name but the unread ones.
pub(super) fn acting() -> Vec<&'static str> {
    let read = |n: &&str| known(n) && !unread().any(|u| u == *n);
    SPEC.names().into_iter().filter(read).collect()
}

/// The owner's checks on `axis_kwargs`, then the native refusals, each by name.
pub(super) fn check_opts(axis: &str, opts: &[(String, Meta)]) -> Result<()> {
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
            if retired_repr(v) != *want {
                return Err(Error::Value(format!(
                    "twin_native axis {axis:?}: {k}={} is not ported natively (only {want})",
                    retired_repr(v)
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

/// Stage-function kwargs the twin leaves at `None` and the stages run without.
const ABSENT: [&str; 4] = [
    "simulate_chemical_shift.b0_T",
    "simulate_chemical_shift.bw_per_pixel_hz",
    "simulate_chemical_shift.fat_fraction_map",
    "simulate_gradient_nonlinearity.sh_coefficients",
];

/// The plane's twin defaults, each under the Python name it mirrors.
pub struct TwinDefaults {
    /// Numeric defaults: the [`LEVELS`], the `snr_range` ends, the clean anchor and the stage
    /// functions' own defaults (`<function>.<kwarg>`).
    pub numbers: Vec<(&'static str, f64)>,
    /// Defaults compared as Python reprs: the [`FIXED`] kwargs, the tissue class and [`ABSENT`].
    pub reprs: Vec<(&'static str, String)>,
    pub inert: Vec<&'static str>,
    pub owned: Vec<&'static str>,
}

pub fn twin_defaults() -> TwinDefaults {
    let mut numbers = LEVELS.to_vec();
    numbers.extend([
        ("snr_min", SNR_DB.0),
        ("snr_max", SNR_DB.1),
        ("RECEIVER_SNR_CLEAN_DB", CLEAN_DB),
        ("simulate_spike_noise.spike_amplitude", f64::from(AMPLITUDE)),
        ("simulate_b1_bias_field.nominal_alpha", B1_ALPHA),
        (
            "simulate_chemical_shift.fat_fraction",
            chemical::FAT_FRACTION,
        ),
        (
            "simulate_gradient_nonlinearity.max_order",
            f64::from(geowarp::gnl_max_order()),
        ),
    ]);
    let mut reprs: Vec<(&str, String)> = FIXED.iter().map(|(k, v)| (*k, (*v).to_owned())).collect();
    reprs.push((
        "magic_angle_tissue_class",
        retired_repr(&Meta::Str(TISSUE_CLASS.to_owned())),
    ));
    reprs.extend(ABSENT.iter().map(|k| (*k, retired_repr(&Meta::None))));
    TwinDefaults {
        numbers,
        reprs,
        inert: INERT.to_vec(),
        owned: OWNED.to_vec(),
    }
}
