//! The options of the M4Raw sources. `Ty::Any` marks a value `Args` has no type for (floats, int
//! lists), which `Options` checks at the read.

use super::super::sample::args::{Spec, Ty};
use super::options::{COMPUTE, MAYBE_INT, PRECISION, opt, req};

pub const M4RAW_REPETITION: Spec = Spec {
    name: "m4raw_repetition",
    options: &[
        opt("substitute_unreadable_groups", Ty::Bool),
        opt("vendor_ids", Ty::Bool),
        req("use_repetitions", Ty::Bool),
        req("target_mode", Ty::Text),
        req("nex_target_exclude_input", Ty::Bool),
        req("nex_fallback", Ty::Text),
        req("coil_processing_mode", Ty::Text),
        req("emit_alternate_input", Ty::Bool),
        req("emit_heldout_repetitions", Ty::Bool),
        req("emit_target_alt", Ty::Bool),
        req("repetition_stack", Ty::Bool),
        opt("nex_registration", Ty::Text),
        opt("nex_shifts", Ty::Text),
        opt("coil_maps", Ty::Bool),
        opt("phase_encode_axis", MAYBE_INT),
        opt("input_repetition", Ty::Text),
        opt("pair_seed", MAYBE_INT),
        opt("source_layout", Ty::Text),
        opt("stacked_combine", Ty::Text),
        opt("r2r_alpha", Ty::Any),
        opt("r2r_split_angle_deg", Ty::Any),
        opt("input_measured", Ty::Bool),
        PRECISION,
        COMPUTE,
    ],
};

pub const M4RAW_TRIPLET: Spec = Spec {
    name: "m4raw_triplet",
    options: &[
        req("views", Ty::Text),
        opt("contrast_ids", Ty::Any),
        PRECISION,
        COMPUTE,
    ],
};

pub const M4RAW_REPETITION_TRIPLET: Spec = Spec {
    name: "m4raw_repetition_triplet",
    options: &[req("pairs", Ty::Text), PRECISION, COMPUTE],
};
