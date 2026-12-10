//! The options of `m4raw_group`: `group` picks the member (`kinds::M4RAW_GROUP`), and each other
//! option is read by the members that list it. `Ty::Any` marks a value `Args` has no type for
//! (floats, int lists), which `Options` checks at the read.

use super::super::sample::args::{Opt, Spec, Ty};
use super::heads::{Fixed, Head};
use super::options::{COMPUTE, MAYBE_INT, PRECISION, opt, req};

pub const M4RAW_GROUP_OPTIONS: &[Opt] = &[
    req("group", Ty::Text),
    opt("substitute_unreadable_groups", Ty::Bool),
    opt("vendor_ids", Ty::Bool),
    opt("use_repetitions", Ty::Bool),
    opt("target_mode", Ty::Text),
    opt("nex_target_exclude_input", Ty::Bool),
    opt("nex_fallback", Ty::Text),
    opt("coil_processing_mode", Ty::Text),
    opt("emit_alternate_input", Ty::Bool),
    opt("emit_heldout_repetitions", Ty::Bool),
    opt("emit_target_alt", Ty::Bool),
    opt("repetition_stack", Ty::Bool),
    opt("nex_registration", Ty::Text),
    opt("nex_shifts", Ty::Text),
    opt("coil_maps", Ty::Bool),
    opt("phase_encode_axis", MAYBE_INT),
    opt("input_repetition", Ty::Text),
    opt("pair_seed", MAYBE_INT),
    opt("source_layout", Ty::Text),
    opt("stacked_combine", Ty::Text),
    opt("views", Ty::Text),
    opt("contrast_ids", Ty::Any),
    opt("pairs", Ty::Text),
    PRECISION,
    COMPUTE,
];

pub const M4RAW_GROUP: Spec = Spec {
    name: "m4raw_group",
    options: M4RAW_GROUP_OPTIONS,
};

/// The private stamp the cross-contrast `stacked` layout serves: the source's coil count, read and
/// removed by the coil head.
pub const COIL_SPLIT: &str = "_coil_split";

/// The `merged` member serves its `n_reps` repetitions stacked along the first axis of `kspace`;
/// the NEX merge is the first head. Under `coil_processing_mode: rss` the `repetitions` member
/// serves its k-space uncombined and complex; the coil combine with the input's reference coils is
/// the second (a combined, real item passes it), with the phase-encode support before it.
pub const M4RAW_GROUP_HEADS: &[Head] = &[
    Head {
        stage: "RepetitionAverage",
        options: &[],
        fixed: &[
            ("mode", Fixed::Text("phase_aligned")),
            ("key", Fixed::Text("kspace")),
            ("count", Fixed::Text("n_reps")),
        ],
        per_arm: &[],
        member: Some("merged"),
    },
    Head {
        stage: "CoilCombineTransform",
        options: &[
            ("precision_mode", "precision"),
            ("compute", "compute"),
            ("phase_encode_axis", "phase_encode_axis"),
        ],
        fixed: &[
            ("method", Fixed::Text("phase_reference_rss")),
            ("reference", Fixed::Text("input")),
            ("split_key", Fixed::Text(COIL_SPLIT)),
            ("self_referenced", Fixed::Texts(&["kspace_source"])),
            (
                "keys",
                Fixed::Texts(&[
                    "input",
                    "target",
                    "kspace_reps",
                    "input_alt",
                    "heldout_a",
                    "heldout_b",
                    "target_alt",
                ]),
            ),
            ("image_key", Fixed::Text("image")),
            ("real_input", Fixed::Text("odd_channels_are_magnitudes")),
            ("pairing", Fixed::Text("slice_interleave")),
            ("mount", Fixed::Text("head")),
            ("precision", Fixed::Text("plan")),
        ],
        per_arm: &[],
        member: Some("repetitions"),
    },
];
